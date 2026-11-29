import io
import json
import subprocess
import urllib.error

import pytest

from triage import llm
from triage.agent import TOOLS, locate, parse_action, run_agent
from triage.evaluate_agent import evaluate, sample
from triage.repo import Snapshots
from triage.significance import bootstrap


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "daemon.rs").write_text("fn start_daemon() {\n    spawn_node_process();\n}\n")
    (tmp_path / "cli.rs").write_text("fn parse_args() {\n    read_command_line();\n}\n")
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"]):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True)
    return Snapshots(str(tmp_path))


CASE = {"issue": 1, "title": "daemon fails to spawn node", "body": "", "base": "HEAD", "files": ["daemon.rs"]}


def scripted(*replies):
    queue = list(replies)
    return lambda messages: queue.pop(0)


def answer(path, quote):
    return json.dumps({"action": "answer", "files": [{"path": path, "quote": quote, "reason": "r"}]})


def test_parse_action_tolerates_fences_and_rejects_junk():
    assert parse_action('Sure:\n```json\n{"action": "read", "path": "a.rs"}\n```')["path"] == "a.rs"
    assert parse_action("no json here {oops") is None
    assert parse_action('{"action": "delete"}') is None


def test_locate_ignores_whitespace_and_rejects_invented_or_tiny_quotes():
    assert locate("spawn_node_process();", "a\n    spawn_node_process();\n") == 2
    assert locate("kill_node_process();", "spawn_node_process();") is None
    assert locate("fn", "fn main() {}") is None


def test_agent_reads_reranks_and_verifies_quotes(repo):
    reply = scripted('{"action": "read", "path": "daemon.rs", "line": 1}', answer("daemon.rs", "spawn_node_process();"))
    result = run_agent(repo, CASE, ["cli.rs", "daemon.rs"], reply)
    assert result["ranked"] == ["daemon.rs", "cli.rs"]
    assert result["evidence"][0]["line"] == 2 and result["evidence"][0]["verified"]
    assert result["steps"] == ["read daemon.rs:1"]


def test_agent_flags_invented_quote(repo):
    result = run_agent(repo, CASE, ["daemon.rs", "cli.rs"], scripted(answer("daemon.rs", "this_line_does_not_exist();")))
    assert result["evidence"][0]["verified"] is False


def test_agent_falls_back_on_unusable_replies_and_unknown_paths(repo):
    replies = scripted("junk", '{"action": "read", "path": "../../etc/passwd"}', answer("nope.rs", "x" * 10), "junk", "junk")
    result = run_agent(repo, CASE, ["cli.rs", "daemon.rs"], replies)
    assert result["ranked"] == ["cli.rs", "daemon.rs"] and not result["answered"] and result["steps"] == []


def test_evaluation_resumes_without_repeating_calls(repo, tmp_path):
    log = str(tmp_path / "log.jsonl")
    retrieve = lambda case: ["cli.rs", "daemon.rs"]
    first = evaluate([CASE], repo, retrieve, scripted(answer("daemon.rs", "spawn_node_process();")), log)
    again = evaluate([CASE], repo, retrieve, scripted(), log)
    assert first == again
    assert first["retriever"]["mrr"] == 0.5 and first["agent"]["mrr"] == 1.0 and first["quotes_verified"] == 1


def test_sample_is_spread_and_stable():
    assert sample(list(range(10)), 5) == [0, 2, 4, 6, 8]
    assert sample([1, 2], 5) == [1, 2]


def test_bootstrap_interval():
    assert bootstrap([0.5] * 20, rounds=200) == (0.5, 0.5, 0.5)
    mean, low, high = bootstrap([1, 0, -1, 0] * 10, rounds=500)
    assert low < mean == 0 < high


def test_client_from_env():
    assert llm.client_from_env({}) is None
    assert llm.client_from_env({"GROQ_API_KEY": "k"}).model == "openai/gpt-oss-120b"
    assert llm.client_from_env({"GEMINI_API_KEY": "k", "LLM_MODEL": "m"}).model == "m"
    with pytest.raises(llm.LLMError):
        llm.client_from_env({"LLM_API_KEY": "k"})


def test_client_retries_rate_limit_then_reports_daily_quota(monkeypatch):
    def limited(after):
        return urllib.error.HTTPError("u", 429, "slow", {"retry-after": after}, io.BytesIO(b"limit"))

    ok = {"choices": [{"message": {"content": "hi"}}], "usage": {"total_tokens": 7}}
    outcomes = [limited("1"), io.BytesIO(json.dumps(ok).encode()), limited("3600")]

    def fake_open(request, timeout):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_open)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    client = llm.ChatClient("http://x", "k", "m")
    assert client([]) == "hi" and client.tokens == 7
    with pytest.raises(llm.LLMError, match="daily quota"):
        client([])


def test_tool_call_form_is_accepted():
    reply = '{"name": "functions.read", "arguments": {"path": "a.rs", "line": 3}}'
    assert parse_action(reply) == {"action": "read", "path": "a.rs", "line": 3}


def test_rejected_tool_call_keeps_the_generation(monkeypatch):
    body = {"error": {"code": "tool_use_failed", "failed_generation": '{"name": "read", "arguments": {}}'}}

    def refuse(request, timeout):
        raise urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(json.dumps(body).encode()))

    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)
    client = llm.ChatClient("http://x", "k", "m")
    assert parse_action(client([]))["action"] == "read"
    assert "tool_use_failed" in client.last_rejection


def test_agent_records_why_replies_were_unusable(repo):
    result = run_agent(repo, CASE, ["daemon.rs"], lambda messages: "I cannot help")
    assert not result["answered"] and result["rejected"][-1]["reply"] == "I cannot help"


def test_real_tool_calls_become_actions_and_tools_are_sent(monkeypatch):
    sent = []
    call = {"function": {"name": "read", "arguments": '{"path": "a.rs"}'}}
    body = {"choices": [{"message": {"content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}]}

    def respond(request, timeout):
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", respond)
    client = llm.client_from_env({"GROQ_API_KEY": "k"}, tools=TOOLS)
    assert parse_action(client([])) == {"path": "a.rs", "action": "read"}
    assert [t["function"]["name"] for t in sent[0]["tools"]] == ["read", "answer"]


def test_aliased_tool_names_from_the_real_failure():
    reply = '{"name": "repo_browser.open_file", "arguments": {"path":"a.rs","line_start":5,"line_end":200}}'
    action = parse_action(reply)
    assert action["action"] == "read" and action["line"] == 5


def test_locate_handles_quotes_spanning_lines_and_line_numbers():
    text = "fn f() {\n    if let Some(max) = self.max_size\n        && entry.len() > max {\n"
    assert locate("if let Some(max) = self.max_size && entry.len() > max {", text) == 2
    assert locate("3: && entry.len() > max {", text) == 3


def test_bare_answer_arguments_from_the_real_failure(repo):
    reply = '{\n "files": [{"path": "daemon.rs", "quote": "spawn_node_process();", "reason": "r"}]\n}'
    result = run_agent(repo, CASE, ["cli.rs", "daemon.rs"], scripted(reply))
    assert result["answered"] and result["ranked"][0] == "daemon.rs" and not result["rejected"]


def test_last_call_forces_the_answer_tool(repo):
    class Reader:
        force_tool = "stale"
        forced = []

        def __call__(self, messages):
            self.forced.append(self.force_tool)
            self.last = list(messages)
            if self.force_tool == "answer":
                return answer("daemon.rs", "spawn_node_process();")
            return '{"action": "read", "path": "daemon.rs"}'

    result = run_agent(repo, CASE, ["daemon.rs"], Reader())
    assert result["answered"] and Reader.forced == [None] * 4 + ["answer"]


def test_locate_accepts_a_typed_backslash_n_but_keeps_real_escapes():
    text = 'todo!("Only UInt8.\n        The ultimate solution")\nprint("a\\nb value");\n'
    assert locate('todo!("Only UInt8.\\n        The ultimate solution")', text) == 1
    assert locate('print("a\\nb value");', text) == 3
    assert locate('todo!("Only UInt16.\\n The ultimate")', text) is None


def test_final_call_is_a_fresh_conversation_and_never_reads(repo):
    seen = []

    def stubborn(messages):
        seen.append(list(messages))
        return '{"action": "read", "path": "daemon.rs"}'

    result = run_agent(repo, CASE, ["daemon.rs"], stubborn)
    final = seen[-1]
    assert len(final) == 2 and "LINES READ SO FAR" in final[1]["content"] and "spawn_node_process" in final[1]["content"]
    assert len(result["steps"]) == 4 and not result["answered"]
    assert result["rejected"][-1]["reason"] == "asked to read on the final call"


def test_forced_tool_is_the_only_one_offered(monkeypatch):
    sent = []

    def respond(request, timeout):
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "x"}}]}).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", respond)
    client = llm.client_from_env({"GROQ_API_KEY": "k"}, tools=TOOLS)
    client.force_tool = "answer"
    client([])
    assert [t["function"]["name"] for t in sent[0]["tools"]] == ["answer"]
    assert sent[0]["tool_choice"]["function"]["name"] == "answer"


def test_locate_matches_a_chain_split_over_lines():
    text = "let x = self\n    .running\n    .get(&id);\n"
    assert locate("let x = self.running.get(&id);", text) == 1
    assert locate("let x = self.stopped.get(&id);", text) is None


def test_report_counts_wins_and_interval():
    from triage.evaluate_agent import report

    row = {"retriever": ["b", "a"], "agent": ["a", "b"], "answered": True, "evidence": []}
    difference = report([(row, ["a"])])["agent_minus_retriever"]["mrr"]
    assert difference["mean"] == 0.5 and difference["better"] == 1 and difference["worse"] == 0
