"""Retrieval methods compared by the evaluation."""
import re
from collections import Counter

from .bm25 import BM25, tokenize
from .repo import Snapshots

RRF_K = 60


def fuse(*rankings: list[str], weights: tuple[float, ...] | None = None) -> list[str]:
    """Reciprocal rank fusion."""
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights or (1.0,) * len(rankings)):
        for position, name in enumerate(ranking, 1):
            scores[name] = scores.get(name, 0.0) + weight / (RRF_K + position)
    return sorted(scores, key=lambda name: (-scores[name], name))


def query_tokens(case: dict) -> list[str]:
    return tokenize(f"{case['title']}\n{case['body']}")


def path_bm25(snapshots: Snapshots, case: dict) -> list[str]:
    files = snapshots.files(case["base"])
    return BM25({path: Counter(tokenize(path)) for path in files}).rank(query_tokens(case))


def content_bm25(snapshots: Snapshots, case: dict) -> list[str]:
    return BM25(snapshots.contents(snapshots.files(case["base"]))).rank(query_tokens(case))


def content_and_path(snapshots: Snapshots, case: dict) -> list[str]:
    return fuse(content_bm25(snapshots, case), path_bm25(snapshots, case))


# What an issue says outright. The weights were chosen on the dev split.
NAMED_WEIGHT = SYMBOL_WEIGHT = 0.3
MAX_DEFINING_FILES = 3  # a name defined in more files than this says little
IDENTIFIER = re.compile(r"\b([A-Za-z]+_\w+|[A-Z][a-z0-9]+[A-Z]\w*)\b")


def named_files(case: dict, files) -> list[str]:
    """Files whose name appears in the issue: full paths first, then in order of mention."""
    text = f"{case['title']}\n{case['body']}"
    found = []
    for path in files:
        if match := re.search(rf"(?<![\w.-]){re.escape(path.rsplit('/', 1)[-1])}(?![\w-])", text):
            found.append((path not in text, match.start(), path))
    return [path for *_, path in sorted(found)]


def defined_symbols(snapshots: Snapshots, case: dict) -> dict[str, list[str]]:
    """path -> identifiers from the issue that the file defines."""
    definitions = snapshots.definitions(snapshots.files(case["base"]))
    owners: dict[str, list[str]] = {}
    for path, names in definitions.items():
        for name in names:
            owners.setdefault(name, []).append(path)
    found: dict[str, list[str]] = {}
    for name in sorted(set(IDENTIFIER.findall(f"{case['title']}\n{case['body']}"))):
        if 0 < len(owners.get(name, ())) <= MAX_DEFINING_FILES:
            for path in owners[name]:
                found.setdefault(path, []).append(name)
    return found


def symbol_files(snapshots: Snapshots, case: dict) -> list[str]:
    """Files defining identifiers from the issue; a name defined once counts for more."""
    found = defined_symbols(snapshots, case)
    owners = Counter(name for names in found.values() for name in names)
    scores = {path: sum(1 / owners[name] for name in names) for path, names in found.items()}
    return sorted(scores, key=lambda path: (-scores[path], path))


def localize(snapshots: Snapshots, case: dict) -> list[str]:
    """The default ranking: text search, helped by the file and symbol names the issue mentions."""
    return fuse(content_bm25(snapshots, case), path_bm25(snapshots, case),
                named_files(case, snapshots.files(case["base"])), symbol_files(snapshots, case),
                weights=(1.0, 1.0, NAMED_WEIGHT, SYMBOL_WEIGHT))


def history_bm25(snapshots: Snapshots, case: dict) -> list[str]:
    """Describe each file by the messages of earlier commits that changed it."""
    files = snapshots.files(case["base"])
    documents = {path: Counter() for path in files}
    for message, changed in snapshots.history(case["base"]):
        for path in changed:
            if path in documents:
                documents[path].update(message)
    return BM25(documents).rank(query_tokens(case))


def content_path_history(snapshots: Snapshots, case: dict) -> list[str]:
    return fuse(content_bm25(snapshots, case), path_bm25(snapshots, case), history_bm25(snapshots, case))
