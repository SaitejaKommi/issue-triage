"""Read source files from any historical snapshot, caching tokens per git blob."""
import re
import subprocess
from collections import Counter

from .bm25 import tokenize
from .dataset import SOURCE_SUFFIXES, git


DEFINITION = re.compile(r"\b(?:fn|struct|enum|trait|class|def|type|const|static|mod|macro_rules!)\s+([A-Za-z_]\w{3,})")


class Snapshots:
    def __init__(self, repo_dir: str):
        self.repo_dir = repo_dir
        self._tokens: dict[str, Counter] = {}
        self._definitions: dict[str, frozenset[str]] = {}
        self._history: dict[str, list[tuple[str, Counter, list[str]]]] = {}

    def files(self, commit: str) -> dict[str, str]:
        """path -> blob sha for every source file at `commit`."""
        result = {}
        for line in git(self.repo_dir, "ls-tree", "-r", commit).splitlines():
            meta, path = line.split("\t", 1)
            if path.endswith(SOURCE_SUFFIXES):
                result[path] = meta.split()[2]
        return result

    def history(self, commit: str) -> list[tuple[Counter, list[str]]]:
        """(message tokens, changed files) for every first-parent commit up to `commit`."""
        if commit not in self._history:
            log = git(self.repo_dir, "log", "--first-parent", "-m", "--name-only", "--format=%x00%H%x01%B%x01", commit)
            entries = []
            for record in log.split("\0")[1:]:
                sha, message, names = record.split("\x01", 2)
                entries.append((sha, Counter(tokenize(message)), [n for n in names.splitlines() if n]))
            self._history[commit] = entries
        return [(tokens, names) for _, tokens, names in self._history[commit]]

    def texts(self, shas: list[str]) -> dict[str, str]:
        """Raw text of the given blobs."""
        if not shas:
            return {}
        raw = subprocess.run(["git", "-C", self.repo_dir, "cat-file", "--batch"], input="\n".join(shas).encode() + b"\n",
                             check=True, capture_output=True).stdout
        result, offset = {}, 0
        for sha in shas:
            end = raw.index(b"\n", offset)
            size = int(raw[offset:end].split()[2])
            result[sha] = raw[end + 1:end + 1 + size].decode(errors="replace")
            offset = end + 2 + size
        return result

    def contents(self, files: dict[str, str]) -> dict[str, Counter]:
        missing = sorted({sha for sha in files.values() if sha not in self._tokens})
        for sha, text in self.texts(missing).items():
            self._tokens[sha] = Counter(tokenize(text))
        return {path: self._tokens[sha] for path, sha in files.items()}

    def definitions(self, files: dict[str, str]) -> dict[str, frozenset[str]]:
        """path -> names of the functions and types the file defines."""
        missing = sorted({sha for sha in files.values() if sha not in self._definitions})
        for sha, text in self.texts(missing).items():
            self._definitions[sha] = frozenset(DEFINITION.findall(text))
        return {path: self._definitions[sha] for path, sha in files.items()}

    def keep(self, files: dict[str, str]) -> None:
        """Forget cached blobs outside `files`, so searching old commits does not grow memory."""
        wanted = set(files.values())
        for cache in (self._tokens, self._definitions):
            for sha in [sha for sha in cache if sha not in wanted]:
                del cache[sha]
