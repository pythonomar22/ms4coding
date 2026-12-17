import unittest

from studybench.experiments import address_aliases, address_screen, address_study, oracle_locations


class AddressStudyTest(unittest.TestCase):
    def test_tool_truncation_cannot_create_fabricated_identifier(self):
        text = (
            "3 matching lines\nmod.py:5:def move():\nmod.py:7:def paint():\n"
            "mod.py:22:def adjust_ba\n... [truncated 74 characters; narrow the request]"
        )
        count, clipped, rows = address_study.unpack(text, "python")
        self.assertEqual((count, clipped), (3, True))
        self.assertEqual(rows, [("mod.py", 5, "move"), ("mod.py", 7, "paint")])
        row = "p.ts:2:export const " + "a" * 400
        self.assertEqual(
            address_study.unpack("1 matching lines\n" + row[:300], "ts")[2], []
        )

    def test_different_file_and_symbol_do_not_match_as_one(self):
        case = {"files": ["a.ts"], "targets": [("a.ts", "Color.red")]}
        rows = [("a.ts", 2, "blue"), ("b.ts", 4, "red")]
        metrics = address_screen.measurements(rows, rows, case)
        self.assertTrue(metrics["file3"])
        self.assertFalse(metrics["pair3"] or metrics["pair_acquired"])

    def test_alias_authoring_keeps_each_file_and_limits_calls(self):
        rows = [(f"src/{i}.ts", 5, "color") for i in range(518)]
        batches = address_aliases.groups(rows)
        self.assertLessEqual(len(batches), 50)
        self.assertEqual({f for g in batches for f, _ in g}, {r[0] for r in rows})
        self.assertEqual(
            address_aliases.accept({"0": "palette", "100": "stray"}, batches[0]), {}
        )

    def test_oracle_pairs_correct_symbol_with_its_declaration_start(self):
        q = {"evidence": [{"path": "colors.py", "start_line": 12, "end_line": 13}]}
        nodes = {
            "colors.py": [
                {"qual": "Color", "start": 1, "end": 22},
                {"qual": "Color.red", "start": 8, "end": 16},
            ]
        }
        self.assertEqual(
            oracle_locations.locations(q, nodes),
            [{"file": "colors.py", "line": 8, "symbol": "Color.red"}],
        )

    def test_reassignment_keeps_all_hints_and_avoids_repeated_files(self):
        entries = {
            k: [{"file": f}]
            for k, f in (("a", "X"), ("b", "X"), ("c", "Y"), ("d", "Z"))
        }
        overlap, _, assigned = oracle_locations.shift("repo", "cohort", entries)
        self.assertEqual(overlap, 0)
        self.assertEqual(set(assigned.values()), set(entries))
