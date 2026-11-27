"""Retrieval methods compared by the evaluation."""
from collections import Counter

from .bm25 import BM25, tokenize
from .repo import Snapshots

RRF_K = 60


def fuse(*rankings: list[str]) -> list[str]:
    """Reciprocal rank fusion."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, name in enumerate(ranking, 1):
            scores[name] = scores.get(name, 0.0) + 1 / (RRF_K + position)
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
