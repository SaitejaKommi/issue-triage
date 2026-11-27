"""Runs the real pipeline over a tiny throwaway git repo with stand-in models."""
import subprocess

import pytest

np = pytest.importorskip("numpy")

from triage.evaluate_semantic import run  # noqa: E402
from triage.repo import Snapshots  # noqa: E402
from triage.semantic import chunks  # noqa: E402


def encode(texts):
    rows = np.array([[t.count("heartbeat"), t.count("yaml"), 1.0] for t in texts], dtype=float)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def score_pairs(pairs):
    return [passage.count("heartbeat") for _, passage in pairs]


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "daemon.rs").write_text("fn heartbeat() {} // heartbeat — timeout\n", encoding="utf-8")
    (tmp_path / "config.rs").write_text("fn parse_yaml() {} // yaml\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "init")
    return str(tmp_path)


def test_chunks_cover_short_and_long_files():
    assert len(chunks("a.rs", "x\n" * 5)) == 1
    long = chunks("a.rs", "\n".join(map(str, range(200))))
    assert long[-1].endswith("199") and all(chunk.startswith("a.rs\n") for chunk in long)


def test_all_methods_run_and_find_the_file(repo, tmp_path_factory):
    cases = [{"title": "heartbeat lost", "body": "heartbeat times out", "base": "HEAD", "files": ["daemon.rs"]}]
    cache = str(tmp_path_factory.mktemp("cache"))
    for _ in range(2):  # second pass reads vectors from disk
        report = run(cases, Snapshots(repo), encode, score_pairs, cache)
        assert {name: row["hit@5"] for name, row in report.items()} == dict.fromkeys(report, 1.0)
        assert report["hybrid_reranked"]["mrr"] == 1.0
        assert report["hybrid"]["names_none"]["n"] == 1  # the issue never mentions daemon.rs
