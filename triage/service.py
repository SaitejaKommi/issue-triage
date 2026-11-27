"""Triage a new issue against the current checkout of the repository."""
import threading
from collections import Counter

from .agent import CANDIDATES, preview, run_agent
from .bm25 import tokenize
from .dataset import git
from .repo import Snapshots
from .retrieve import content_and_path


class Triager:
    """`embedding_index` switches retrieval to hybrid; `complete` enables the agent."""

    def __init__(self, repo_dir: str, embedding_index=None, complete=None):
        self.snapshots = Snapshots(repo_dir)
        self.commit = git(repo_dir, "rev-parse", "HEAD").strip()
        self.index, self.complete = embedding_index, complete
        self.method = "hybrid" if embedding_index else "bm25"
        self._lock = threading.Lock()  # the token and vector caches are not thread-safe

    def triage(self, title: str, body: str, use_agent: bool = False, limit: int = 10) -> dict:
        case = {"title": title, "body": body, "base": self.commit}
        with self._lock:
            if self.index:
                from .semantic import hybrid

                ranked = hybrid(self.index, case)
            else:
                ranked = content_and_path(self.snapshots, case)
        result = {"commit": self.commit, "method": self.method, "agent": False, "note": None}
        evidence = {}
        if use_agent:
            if not self.complete:
                result["note"] = "No LLM key is configured, so these are retrieval results."
            else:
                run = run_agent(self.snapshots, case, ranked, self.complete)
                ranked, result["agent"] = run["ranked"], run["answered"]
                evidence = {item["path"]: item for item in run["evidence"]}
                if not run["answered"]:
                    result["note"] = "The agent gave no usable answer, so these are retrieval results."
        top = ranked[:limit]
        files = self.snapshots.files(self.commit)
        texts = self.snapshots.texts([files[path] for path in top])
        query = Counter(tokenize(f"{title}\n{body}"))
        result["files"] = [{"path": path, "matches": preview(texts[files[path]], query),
                            "evidence": evidence.get(path)} for path in top]
        return result

    def warm(self) -> None:
        """Index everything once so the first request is fast."""
        self.triage("warm up", "", limit=min(CANDIDATES, 1))
