import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from studybench.run import write_json
from studybench.experiments import opening_query


class ConcurrentArtifactsTest(unittest.TestCase):
    def test_concurrent_replacement_preserves_other_files_and_publishes_complete_json(
        self,
    ):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            result = root / "grid.json"
            unrelated = root / "grid.tmp"
            unrelated.write_text("other work")
            values = [{"draw": i, "payload": [i] * 300} for i in range(32)]
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda v: write_json(result, v), values))
            self.assertIn(json.loads(result.read_text()), values)
            self.assertEqual(unrelated.read_text(), "other work")
            self.assertEqual(
                {p.name for p in root.iterdir()}, {"grid.tmp", "grid.json"}
            )

    def test_first_published_frozen_configuration_wins(self):
        values = [{"seed": i % 2} for i in range(6)]
        gate = threading.Barrier(len(values), timeout=10)

        def simultaneous_write(path, value, **kwargs):
            gate.wait()
            return write_json(path, value, **kwargs)

        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "config.json"

            def attempt(v):
                try:
                    opening_query.freeze(path, v)
                except ValueError as exc:
                    self.assertIn("Frozen experiment changed", str(exc))
                    return False
                return True

            with (
                patch.object(opening_query, "write_json", simultaneous_write),
                ThreadPoolExecutor(max_workers=len(values)) as pool,
            ):
                stored = list(pool.map(attempt, values))
            winner = json.loads(path.read_text())
            self.assertEqual(stored, [v == winner for v in values])
