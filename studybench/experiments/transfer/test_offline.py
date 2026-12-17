"""Exercise reservation, pairing and nonlinear averaging without accessing exam data."""
import asyncio
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ...expertise import expertise
from ..confirm.billing import charge, ledger, usage
from . import statistics as stats
from . import teach


class TransferTests(unittest.TestCase):
    def test_quota(self):
        async def dummy(client, **kwargs):
            if client == "failed":
                raise TimeoutError
            return SimpleNamespace(sequences=[SimpleNamespace(tokens=[1, 2])])

        args = dict(prompt=SimpleNamespace(length=1000), sampling_params=SimpleNamespace(max_tokens=1000),
                    num_samples=1)
        with tempfile.TemporaryDirectory() as temp, closing(ledger(Path(temp) / "usage")) as db, \
                patch.object(teach.tinker.SamplingClient, "sample", dummy):
            request = teach.meter(db, "example", .001)
            asyncio.run(request("test", **args))
            self.assertAlmostEqual(usage(db)[0], charge(1000, 2))
            with self.assertRaises(TimeoutError):
                asyncio.run(request("failed", **args))
            self.assertEqual(usage(db)[1:], (2, 1))
            self.assertAlmostEqual(usage(db)[0], charge(1000, 2) + charge(1000, 1000))
            with self.assertRaises(RuntimeError):
                asyncio.run(request("extra", **args))

    def test_curves_and_interaction(self):
        keys = tuple(("test", n, str(i), str(i)) for n in stats.EXAM for i in range(4))
        cells = {}
        for a, b in stats.CELLS:
            cost = {"direct": 3000, "k5": 15000, "k20": 90000}.get(b, 3000)
            score = {"direct": 20, "k5": 50, "k20": 80}.get(b, 15)
            if a == "long" and b == "k5":
                score += 10
            cells[a, b] = {q: {i: dict(cost=cost * (2 if q[1] == stats.EXAM[0] else 1),
                                        score=score, output=cost / 2) for i in range(3)} for q in keys}
        results = stats.analyze(keys, cells)["overall"]
        self.assertEqual(len(stats.CELLS), 28)
        for name in ("code", "book"):
            np.testing.assert_allclose(results["scores"][name + " interaction"], -10)
        expected = [expertise([(3000 * k, 20), (15000 * k, 60), (90000 * k, 80)]) for k in (2, 1, 1, 1)]
        np.testing.assert_allclose(results["long"]["E3"], np.mean(expected))
        self.assertGreaterEqual(results["long"]["extended"][0], results["long"]["E3"][0])
