"""Read source files from any historical snapshot, caching tokens per git blob."""
import subprocess
from collections import Counter

from .bm25 import tokenize
from .dataset import SOURCE_SUFFIXES, git


class Snapshots:
    def __init__(self, repo_dir: str):
        self.repo_dir = repo_dir
        self._tokens: dict[str, Counter] = {}

    def files(self, commit: str) -> dict[str, str]:
        """path -> blob sha for every source file at `commit`."""
        result = {}
        for line in git(self.repo_dir, "ls-tree", "-r", commit).splitlines():
            meta, path = line.split("\t", 1)
            if path.endswith(SOURCE_SUFFIXES):
                result[path] = meta.split()[2]
        return result

    def contents(self, files: dict[str, str]) -> dict[str, Counter]:
        missing = sorted({sha for sha in files.values() if sha not in self._tokens})
        if missing:
            raw = subprocess.run(["git", "-C", self.repo_dir, "cat-file", "--batch"], input="\n".join(missing).encode() + b"\n",
                                 check=True, capture_output=True).stdout
            offset = 0
            for sha in missing:
                end = raw.index(b"\n", offset)
                size = int(raw[offset:end].split()[2])
                self._tokens[sha] = Counter(tokenize(raw[end + 1:end + 1 + size].decode(errors="replace")))
                offset = end + 2 + size
        return {path: self._tokens[sha] for path, sha in files.items()}
