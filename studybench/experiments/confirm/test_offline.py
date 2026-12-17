"""In-memory tests for the supplementary analyses and spending limits."""
import asyncio
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ...config import PAID_MODEL
from ...expertise import expertise
from . import billing, decomposition, reading
from .candidates import repair_imports
from .evaluate import GRID
from .panel import Nearest, overlap
from .review import passed
from .statistics import balanced, compare, expertise_draws, repository_weights, weights


class ConfirmTests(unittest.TestCase):
    def test_allocation(self):
        a, b = np.array([[2300, 15000, 60000]]), np.array([[4500, 9000, 78000]])
        s, t = np.array([[23, 52, 81]]), np.array([[22, 46, 88]])
        d = decomposition.factors(a, s, b, t)
        np.testing.assert_allclose(d["difference"], d["score_component"] + d["cost_component"])
        self.assertEqual(decomposition.factors(a, s, a, t)["cost_component"][0], 0.)
        self.assertEqual(decomposition.factors(a, s, b, s)["score_component"][0], 0.)

    def test_mixtures(self):
        costs = np.array([[7, 1, 4], [1, 7, 1], [3, 2, 3]])
        scores = np.array([[90, 30, 40], [20, 0, 50], [30, 70, 80]])
        # Skip a dominated middle policy, prefer the cheaper point, handle ties.
        np.testing.assert_allclose(decomposition.envelope(costs, scores, 4), [60, 50, 80])
        np.testing.assert_allclose(decomposition.envelope(costs, scores, 7), [90, 50, 80])
        with self.assertRaises(ValueError):
            decomposition.envelope(costs, scores, 1)

    def test_crossed_readers(self):
        row = dict(role="assistant", content="draft", reasoning_content="prior", tool_calls=[{"id": "x"}])
        call, = reading.strip([row])
        self.assertEqual(call, dict(role="assistant", content="", tool_calls=[{"id": "x"}]))
        self.assertEqual(row["content"], "draft")
        with self.assertRaises(ValueError):
            reading.strip([dict(role="assistant", content="draft")])
        factors = reading.contrasts(dict(zip(reading.ARMS, (10., 11., 16., 21.))))
        self.assertEqual(factors["search"], 8.)
        self.assertEqual(factors["reader"], 3.)
        self.assertEqual(factors["interaction"], 4.)
        self.assertEqual(factors["diagonal"], factors["search"] + factors["reader"])

    def test_matching(self):
        index = Nearest([{"question": "A. Check the BLUE case, please."}])
        self.assertEqual(index.similarity("A check THE blue case please!"), 1)
        self.assertEqual(index.similarity("What are the green deployment rules?"), 0)
        self.assertEqual(overlap({1, 2, 3}, {2, 3}), 1)
        self.assertEqual(overlap({1, 2, 3}, {3, 4}), .5)

    def test_thresholds(self):
        self.assertTrue(passed(dict(gold=85, other=25, blind=40)))
        for row in [(84, 25, 40), (85, 26, 40), (85, 25, 41)]:
            self.assertFalse(passed(dict(zip(("gold", "other", "blind"), row))))

    def test_repair_only_dependency(self):
        code = """const { drizzle } = await import(Bun.resolveSync('drizzle-orm/pg-proxy', import.meta.dir + '/server'));
assert.equal(tally(), 7);"""
        self.assertEqual(repair_imports(code),
                         "const { drizzle } = await import('./server/node_modules/drizzle-orm/pg-proxy');\n"
                         "assert.equal(tally(), 7);")
        self.assertEqual(repair_imports("Bun.file(import.meta.dir + '/server')"),
                         "Bun.file(import.meta.dir + '/server')")

    def test_paired_bootstrap_and_dominated_points(self):
        keys = tuple(("confirm", n, f"t{i % 2}", str(i)) for n in ("commerce", "openbot") for i in range(5))
        data = {}
        for b, arms in GRID.items():
            cost, score = {"direct": (1800, 25), "k5": (17500, 80), "k20": (60000, 87)}.get(b, (3000, 10))
            for a in arms:
                data[a, b] = {q: {i: dict(cost=cost, score=score - (a == "code") * 5) for i in range(3)}
                              for q in keys}
        diff = compare(data["book", "k5"], data["code", "k5"], keys)
        for v in diff.values():
            np.testing.assert_allclose(v, [5, 5, 5])
        e = expertise_draws(data, "book", keys, mode="all")
        np.testing.assert_allclose(e["E3"], expertise([(1800, 25), (17500, 80), (60000, 87)]))
        np.testing.assert_allclose(e["E2"], expertise([(1800, 25), (17500, 80)]))

    def test_independent_repository_draws(self):
        keys = tuple(("confirm", n, f"t{i % 2}", str(i)) for n in ("commerce", "openbot") for i in range(5))
        for topics in (True, False):
            a, b = (repository_weights(keys, n, topics) for n in ("commerce", "openbot"))
            self.assertFalse(np.array_equal(a, b))
            np.testing.assert_allclose(a.sum(axis=1), 1)
            np.testing.assert_allclose(b.sum(axis=1), 1)
            np.testing.assert_allclose(np.column_stack((a, b)) / 2, weights(keys, topics))
            unbalanced = keys[3:]
            np.testing.assert_allclose(balanced(unbalanced, topics)[:, :2].sum(axis=1), .5)

    def test_reserve_before_sending_and_keep_failed_charge(self):
        async def request(send):
            return await send()

        async def success():
            return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=1000))

        async def failure():
            raise TimeoutError

        with tempfile.TemporaryDirectory() as tmp, patch.object(billing, "DB", Path(tmp)/"test.db"), \
                closing(billing.ledger()) as db:
            client = SimpleNamespace(model=PAID_MODEL, max_output=65536, context=1000000, _request=request)
            billing.meter(client, "test", db, ceiling=.20)
            asyncio.run(client._request(success))
            self.assertAlmostEqual(billing.usage(db)[0], .00065)
            with self.assertRaises(TimeoutError):
                asyncio.run(client._request(failure))
            with self.assertRaisesRegex(RuntimeError, "cap reached"):
                asyncio.run(client._request(success))
            self.assertEqual(billing.usage(db)[1:], (2, 1))
            self.assertAlmostEqual(billing.usage(db)[0], billing.MAX_CALL + .00065)

    def test_reconcile_only_matching_receipts(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(billing, "DB", Path(tmp)/"test.db"), \
                patch.object(billing, "RUNS_DIR", Path(tmp)), closing(billing.ledger()) as db:
            db.execute("INSERT INTO usage VALUES ('test', .00065, 1000, 1000)")
            db.execute("INSERT INTO usage VALUES ('test', ?, NULL, NULL)", (billing.MAX_CALL,))
            db.commit()
            p = Path(tmp) / "test/trials/one/nostudy/k20"
            p.mkdir(parents=True)
            record = {"model": PAID_MODEL, "calls": [dict(prompt_tokens=1000, completion_tokens=1000,
                                                          cached_tokens=800)]}
            (p / "answer.json").write_text(json.dumps(record))
            billing.reconcile(db)
            billing.reconcile(db)
            self.assertAlmostEqual(billing.usage(db)[0], billing.MAX_CALL + .00065 - .135 * 800 / 1e6)
            (p / "duplicate.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "matching reservation"):
                billing.reconcile(db)
