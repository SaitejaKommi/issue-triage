from collections import Counter

from triage.bm25 import BM25, tokenize
from triage.dataset import closing_references
from triage.evaluate import split
from triage.gate import check
from triage.metrics import recall_at, reciprocal_rank
from triage.retrieve import fuse


def test_tokenizer_splits_identifiers_and_keeps_the_original():
    assert {"spawn_node", "spawn", "node"} <= set(tokenize("spawn_node"))
    assert {"dataflowdaemon", "dataflow", "daemon"} <= set(tokenize("DataflowDaemon"))


def test_bm25_ranks_the_matching_document_first():
    docs = {"a.rs": Counter(tokenize("heartbeat timeout daemon")), "b.rs": Counter(tokenize("parse yaml config"))}
    assert BM25(docs).rank(tokenize("daemon heartbeat"))[0] == "a.rs"


def test_closing_keywords_only():
    assert closing_references("Fixes #12, closes: #7. Related to #99") == {12, 7}


def test_metrics():
    assert recall_at(["a", "b", "c"], ["b", "z"], 2) == 0.5
    assert reciprocal_rank(["a", "b"], ["b"]) == 0.5
    assert reciprocal_rank(["a"], ["b"]) == 0.0


def test_split_is_chronological():
    cases = [{"created_at": f"2026-01-{day:02d}"} for day in range(10, 0, -1)]
    dev, test = split(cases)
    assert len(test) == 3 and max(c["created_at"] for c in dev) < min(c["created_at"] for c in test)


def test_fusion_prefers_items_ranked_well_by_both():
    assert fuse(["a", "b", "c"], ["b", "c", "a"])[0] == "b"


def test_gate_reports_regressions():
    report = {"methods": {"bm25_content_plus_path": {"test": {"recall@5": 0.1, "recall@10": 0.9, "mrr": 0.9}}}}
    assert check(report) == ["recall@5: 0.1 < 0.65"]
