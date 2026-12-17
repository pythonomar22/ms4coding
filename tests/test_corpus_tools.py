import subprocess
import tempfile
import unittest
from pathlib import Path

from studybench.tools import Repo


class CorpusReadTest(unittest.IsolatedAsyncioTestCase):
    async def test_read_and_glob_use_the_same_tracked_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", directory], check=True)
            (root / "café.txt").write_text("tracked example\n")
            (root / "generated.txt").write_text("local build output\n")
            subprocess.run(["git", "-C", directory, "add", "café.txt"], check=True)
            repo = Repo(root)
            self.assertEqual(repo.files, ["café.txt"])
            self.assertIn("tracked example", await repo.read_file("./café.txt"))
            with self.assertRaises(FileNotFoundError):
                await repo.read_file("generated.txt")



class ToolOutputTest(unittest.IsolatedAsyncioTestCase):
    """Harness version 2: nothing is hidden silently and every header is true."""

    def repo(self, directory: str) -> Repo:
        root = Path(directory)
        subprocess.run(["git", "init", "-q", directory], check=True)
        for i in range(400):
            path = root / ("app" if i < 300 else "server") / f"module_{i:03d}_with_a_long_descriptive_name.ts"
            path.parent.mkdir(exist_ok=True)
            path.write_text("export const needle = 1;\n")
        (root / "big.txt").write_text("".join(f"line {i} " + "y" * 80 + "\n" for i in range(1, 301)))
        (root / "README.md").write_text("hello\n")
        subprocess.run(["git", "-C", directory, "add", "-A"], check=True)
        return Repo(root)

    async def test_a_long_listing_says_what_it_left_out(self):
        with tempfile.TemporaryDirectory() as directory:
            out = await self.repo(directory).call("glob", '{"pattern": "**/*.ts"}')
            self.assertTrue(out.startswith("400 files\n"))
            self.assertLessEqual(len(out), 8000)
            self.assertRegex(out.splitlines()[-1], r"more not shown: .*server/ 100")

    async def test_the_root_can_be_listed(self):
        with tempfile.TemporaryDirectory() as directory:
            out = await self.repo(directory).call("glob", '{"pattern": "*"}')
            self.assertEqual(out.splitlines(), ["2 files, 2 directories", "app/", "server/", "README.md", "big.txt"])

    async def test_grep_filters_by_path_pattern_or_file_name(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = self.repo(directory)
            by_path = await repo.call("grep", '{"pattern": "needle", "glob": "server/**/*.ts"}')
            self.assertTrue(by_path.startswith("100 matching lines\n"))
            self.assertNotIn("\napp/", by_path)
            by_name = await repo.call("grep", '{"pattern": "needle", "glob": "*_399_*.ts"}')
            self.assertTrue(by_name.startswith("1 matching lines\n"))

    async def test_a_read_names_the_lines_it_shows(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = self.repo(directory)
            out = (await repo.call("read_file", '{"path": "big.txt"}')).splitlines()
            shown = [int(row.split()[0]) for row in out[1:-1]]
            self.assertEqual(out[0], f"big.txt (lines 1-{shown[-1]} of 300)")
            self.assertEqual(out[-1], f"... [cut at the size limit: continue from line {shown[-1] + 1}]")
            self.assertLess(shown[-1], 200)
            self.assertIn("no lines 9-3", await repo.call("read_file", '{"path": "big.txt", "start_line": 9, "end_line": 3}'))
