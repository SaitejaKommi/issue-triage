"""Triage an issue against the repository: current code, or the code as it was when a closed issue was filed."""
import threading

from .agent import CANDIDATES, run_agent
from .dataset import git
from .explain import matching_lines, rarity
from .related import load, related
from .repo import Snapshots
from .retrieve import defined_symbols, localize, named_files


class Triager:
    """`embedding_index` switches retrieval to hybrid; `complete` enables the agent."""

    def __init__(self, repo_dir: str, embedding_index=None, complete=None, past_cases=None):
        self.repo_dir = repo_dir
        self.snapshots = Snapshots(repo_dir)
        self.commit = git(repo_dir, "rev-parse", "HEAD").strip()
        self.has_history = git(repo_dir, "rev-parse", "--is-shallow-repository").strip() == "false"
        self.index, self.complete = embedding_index, complete
        self.past_cases = load() if past_cases is None else past_cases
        self.method = "hybrid" if embedding_index else "bm25"
        self._lock = threading.Lock()  # the token and vector caches are not thread-safe

    def date_of(self, commit: str) -> str:
        return git(self.repo_dir, "log", "-1", "--format=%cs", commit).strip()

    def snapshot_for(self, filed_at: str | None, closed: bool) -> tuple[str, str | None]:
        """The commit to search, and anything the reader must know about that choice.

        A closed issue's fix is probably in today's code, so search the code from before it was filed.
        """
        if filed_at and filed_at[:10] > self.date_of(self.commit):
            return self.commit, "This issue is newer than the code searched."
        if closed and filed_at:
            if self.has_history:
                base = git(self.repo_dir, "rev-list", "-1", "--first-parent", f"--before={filed_at}",
                           self.commit).strip()
                if base:
                    return base, ("This issue is closed, so this searched the code as it was when the issue was "
                                  "filed. A later fix is not in it.")
            return self.commit, ("This issue is closed and older code is not available here, so the fix may already "
                                 "be in the code searched. Do not judge accuracy from this result.")
        return self.commit, None

    def triage(self, title: str, body: str, use_agent: bool = False, limit: int = 10, *,
               number: int | None = None, filed_at: str | None = None, closed: bool = False) -> dict:
        with self._lock:  # not held during the LLM calls, which are slow
            base, notice = self.snapshot_for(filed_at, closed)
            case = {"title": title, "body": body, "base": base}
            if self.index:
                from .semantic import hybrid

                ranked = hybrid(self.index, case)
            else:
                ranked = localize(self.snapshots, case)
        result = {"commit": base, "commit_date": self.date_of(base), "notice": notice, "method": self.method,
                  "agent": False, "note": None}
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
        with self._lock:
            files = self.snapshots.files(base)
            issue = f"{title}\n{body}"
            weights = rarity(self.snapshots.contents(files))
            texts = self.snapshots.texts([files[path] for path in top])
            named, symbols = set(named_files(case, files)), defined_symbols(self.snapshots, case)
            result["files"] = [{"path": path, "named": path in named, "defines": symbols.get(path, [])[:4],
                                "matches": matching_lines(texts[files[path]], issue, weights),
                                "evidence": evidence.get(path)} for path in top]
            result["related"] = related(self.past_cases, title, body, number, filed_at if closed else None)
            if base != self.commit:
                self.snapshots.keep(self.snapshots.files(self.commit))
        return result

    def warm(self) -> None:
        """Index everything once so the first request is fast."""
        self.triage("warm up", "", limit=min(CANDIDATES, 1))
