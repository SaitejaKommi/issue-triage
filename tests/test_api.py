import io
import json
import urllib.error

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from tests.test_agent import repo  # noqa: E402,F401
from triage import api  # noqa: E402
from triage.api import AGENT_PER_MINUTE, create_app  # noqa: E402
from triage.llm import LLMError  # noqa: E402
from triage.service import Triager  # noqa: E402


def client(repo, complete=None):
    return TestClient(create_app(lambda: Triager(repo.repo_dir, complete=complete)))


def test_page_health_and_ranking(repo):
    with client(repo) as http:
        assert "issue-triage" in http.get("/").text
        assert http.get("/preview.png").headers["content-type"] == "image/png"
        assert http.get("/health").json()["agent"] is False
        data = http.post("/api/triage", json={"title": "daemon fails to spawn node"}).json()
        assert data["files"][0]["path"] == "daemon.rs" and "spawn_node_process" in data["files"][0]["matches"]


def test_rejects_empty_and_oversized_input(repo):
    with client(repo) as http:
        assert http.post("/api/triage", json={}).status_code == 422
        assert http.post("/api/triage", json={"title": "x" * 301}).status_code == 422
        assert http.post("/api/triage", json={"issue": -1}).status_code == 422


def test_agent_without_key_says_so(repo):
    with client(repo) as http:
        data = http.post("/api/triage", json={"title": "daemon", "agent": True}).json()
        assert data["agent"] is False and "No LLM key" in data["note"]


def test_agent_evidence_and_rate_limit(repo):
    reply = json.dumps({"action": "answer", "files": [{"path": "cli.rs", "quote": "read_command_line();", "reason": "r"}]})
    with client(repo, lambda messages: reply) as http:
        for _ in range(AGENT_PER_MINUTE):
            data = http.post("/api/triage", json={"title": "daemon", "agent": True}).json()
        assert data["agent"] and data["files"][0]["path"] == "cli.rs" and data["files"][0]["evidence"]["line"] == 2
        assert http.post("/api/triage", json={"title": "daemon", "agent": True}).status_code == 429


def test_llm_failure_is_a_clean_502(repo):
    def broken(messages):
        raise LLMError("secret detail")

    with client(repo, broken) as http:
        response = http.post("/api/triage", json={"title": "daemon", "agent": True})
        assert response.status_code == 502 and "secret" not in response.text


def test_issue_number_is_fetched_from_github(repo, monkeypatch):
    seen = []

    def fake_open(request, timeout):
        seen.append(request.full_url)
        return io.BytesIO(json.dumps({"title": "daemon fails to spawn node", "body": None}).encode())

    with client(repo) as http:
        monkeypatch.setattr(api.urllib.request, "urlopen", fake_open)
        data = http.post("/api/triage", json={"issue": 7}).json()
    assert seen == ["https://api.github.com/repos/dora-rs/dora/issues/7"] and data["title"] == "daemon fails to spawn node"


def test_github_refusal_says_what_to_do(repo, monkeypatch):
    def refuse(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 403, "rate limited", {}, None)

    with client(repo) as http:
        monkeypatch.setattr(api.urllib.request, "urlopen", refuse)
        response = http.post("/api/triage", json={"issue": 7})
    assert response.status_code == 502 and "Paste the title" in response.json()["detail"]
