"""Small, offline fixtures for tests that work with repository files and practice records."""
import json
import subprocess

import pytest


@pytest.fixture
def practice_checkout(tmp_path, monkeypatch):
    """Exercise file discovery, parsing and line attribution without cloning Commerce."""
    from studybench.practice import corpus, graph, units
    from studybench.train import episode

    monkeypatch.setattr(corpus, "CODEBASE_DIR", tmp_path)
    monkeypatch.setattr(corpus, "OUT", tmp_path / "records")
    monkeypatch.setattr(episode, "CODEBASE_DIR", tmp_path)
    monkeypatch.setattr(episode, "_repos", {})
    repo = tmp_path / "commerce"
    # The voting examples refer to lines 120–144 inside a function and
    # lines 170–183 outside it. Keep the line numbers stable across versions.
    files = {
        "merchant-agent/core/merchant_agent/__init__.py": "",
        "merchant-agent/core/merchant_agent/changes.py": "class ChangeLedger:\n    pass\n",
        "examples/retail/__init__.py": "",
        "examples/retail/api/__init__.py": "",
        "examples/retail/api/mock_merchant.py": "def mock():\n    pass\n",
        "commerce-common/commerce_common/config.py": "# config\n" * 70,
        "commerce-common/commerce_common/presentation.py": (
            "# header\n" * 109 + "def run_presentation():\n" + "    pass\n" * 40 + "# footer\n" * 50
        ),
    }
    for relative, contents in files.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-f", "--", *files], check=True)
    graph.load.cache_clear()
    units.lines_of.cache_clear()
    try:
        result = graph.build("commerce", list(files))
        corpus.CORPORA["commerce"].out("graph.json").write_text(json.dumps(result))
        yield
    finally:
        units.lines_of.cache_clear()
        graph.load.cache_clear()


@pytest.fixture
def practice_questions(tmp_path, monkeypatch):
    """Each definition occurs twice. Adjacent definitions share the boundary line."""
    from studybench.practice import corpus, units

    monkeypatch.setattr(corpus, "CODEBASE_DIR", tmp_path)
    monkeypatch.setattr(corpus, "OUT", tmp_path / "records")
    units.lines_of.cache_clear()
    try:
        for name in ("openbot", "commerce"):
            repo = tmp_path / name
            repo.mkdir()
            filename = "inventory." + corpus.CORPORA[name].ext
            (repo / filename).write_text("item\n" * 301)
            with corpus.CORPORA[name].out("contracts", "prompts.jsonl").open("w") as file:
                for i in range(100):
                    definition = {"id": f"item{i}", "path": filename, "qual": f"item{i}",
                                  "start": 3 * i + 1, "end": 3 * i + 4}
                    for j in range(2):
                        task = {"id": f"{name}-{i}-{j}", "source_defs": [definition],
                                "prompt": "Count the items.", "shown": [], "cases": [[]], "outputs": [0]}
                        print(json.dumps(task), file=file)
        yield
    finally:
        units.lines_of.cache_clear()
