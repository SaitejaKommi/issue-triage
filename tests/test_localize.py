import io
import json
import os
import subprocess

import pytest

from triage.explain import matching_lines, rarity
from triage.related import related
from triage.repo import Snapshots
from triage.retrieve import defined_symbols, localize, named_files
from triage.service import Triager


def commit(repo, files: dict[str, str], date: str) -> None:
    for name, text in files.items():
        (repo / name).write_text(text)
    env = {**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
    for args in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, env=env)


@pytest.fixture
def history(tmp_path):
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)
    commit(tmp_path, {"daemon.rs": "fn spawn_inner() {\n    store_time();\n}\n",
                      "metrics.rs": "fn sample() {\n    daemon();\n}\n"}, "2026-01-01T00:00:00Z")
    commit(tmp_path, {"daemon.rs": "fn spawn_inner() {\n    store_pid_first();\n}\n"}, "2026-03-01T00:00:00Z")
    return tmp_path


def test_named_files_and_defined_symbols(history):
    snapshots = Snapshots(str(history))
    case = {"title": "stale pid", "body": "`spawn_inner` is wrong, see metrics.rs", "base": "HEAD"}
    assert named_files(case, snapshots.files("HEAD")) == ["metrics.rs"]
    assert defined_symbols(snapshots, case) == {"daemon.rs": ["spawn_inner"]}
    assert set(localize(snapshots, case)[:2]) == {"daemon.rs", "metrics.rs"}


def test_closed_issue_searches_the_code_from_before_its_fix(history):
    triager = Triager(str(history), past_cases=[])
    old = triager.triage("spawn_inner stores time", "", closed=True, filed_at="2026-02-01T00:00:00Z")
    new = triager.triage("spawn_inner stores time", "", closed=False, filed_at="2026-02-01T00:00:00Z")
    assert old["commit"] != new["commit"] == triager.commit and "later fix is not in it" in old["notice"]
    first = {file["path"]: file["matches"] for file in old["files"]}["daemon.rs"]
    assert "store_time" in first and "store_pid_first" not in first and new["notice"] is None


def test_without_history_a_closed_issue_is_flagged(history, tmp_path_factory):
    shallow = tmp_path_factory.mktemp("shallow")
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"file://{history}", str(shallow)], check=True)
    triager = Triager(str(shallow), past_cases=[])
    result = triager.triage("spawn_inner", "", closed=True, filed_at="2026-02-01T00:00:00Z")
    assert result["commit"] == triager.commit and "may already be in the code" in result["notice"]


def test_matching_lines_prefer_rare_words_and_quoted_code():
    text = "// the node and the daemon\nlet a = 1;\nlet b = 2;\nlet c = 3;\nlet d = 4;\nself.spawned_at.store(now);\n"
    weights = rarity({"a": {"the": 1, "node": 1, "daemon": 1}, "b": {"the": 1, "node": 1}, "c": {"spawned_at": 1}})
    out = matching_lines(text, "the node daemon is stale because of\n    self.spawned_at.store(now);", weights)
    assert "6: self.spawned_at.store(now);" in out


def test_related_issues_never_come_from_the_future():
    from collections import Counter

    cases = [{"issue": n, "title": f"t{n}", "files": ["a.rs"], "closed_at": date, "tokens": Counter(["daemon"])}
             for n, date in ((1, "2026-01-01"), (2, "2026-05-01"), (3, "2026-01-02"))]
    assert [item["issue"] for item in related(cases, "daemon", "", number=3, before="2026-03-01")] == [1]


def test_issue_lookup_is_cached_and_pull_requests_are_refused(history, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from triage import api

    calls = []

    def fake_open(request, timeout):
        number = int(request.full_url.rsplit("/", 1)[-1])
        calls.append(number)
        data = {"title": "spawn_inner", "body": "", "state": "closed", "created_at": "2026-02-01T00:00:00Z"}
        if number == 8:
            data["pull_request"] = {}
        return io.BytesIO(json.dumps(data).encode())

    with TestClient(api.create_app(lambda: Triager(str(history), past_cases=[]))) as http:
        monkeypatch.setattr(api.urllib.request, "urlopen", fake_open)
        for _ in range(2):
            result = http.post("/api/triage", json={"issue": 7}).json()
        assert calls == [7] and "later fix is not in it" in result["notice"]
        assert http.post("/api/triage", json={"issue": 8}).status_code == 422
