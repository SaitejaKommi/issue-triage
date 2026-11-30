"""Earlier fixed issues with similar text, and the files their fixes changed.

Shown to the reader as a lead only. It is not part of the ranking: adding it did not help on the test split.
"""
import json
from collections import Counter
from pathlib import Path

from .bm25 import BM25, tokenize

CASES = Path(__file__).parent.parent / "data" / "cases.jsonl"


def load(path: Path = CASES) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle]
    for case in cases:
        case["tokens"] = Counter(tokenize(f"{case['title']}\n{case['body']}"))
    return cases


def related(cases: list[dict], title: str, body: str, number: int | None = None,
            before: str | None = None, limit: int = 3) -> list[dict]:
    """`before` keeps only issues already closed then, so an old issue sees no later fixes."""
    past = {case["issue"]: case for case in cases
            if case["issue"] != number and (before is None or (case.get("closed_at") or "9") < before)}
    scores = BM25({issue: case["tokens"] for issue, case in past.items()}).scores(tokenize(f"{title}\n{body}"))
    top = sorted((issue for issue in scores if scores[issue] > 0), key=lambda issue: (-scores[issue], issue))[:limit]
    return [{"issue": issue, "title": past[issue]["title"], "files": past[issue]["files"]} for issue in top]
