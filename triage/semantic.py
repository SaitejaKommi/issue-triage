"""Embedding retrieval and cross-encoder reranking. Models are injected so tests need no downloads."""
import os

import numpy as np

from .repo import Snapshots
from .retrieve import content_and_path, fuse

CHUNK_LINES, OVERLAP, MAX_CHUNKS = 60, 10, 20
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def chunks(path: str, text: str) -> list[str]:
    """Overlapping line windows, each prefixed with the file path. Long files are truncated."""
    lines = text.splitlines() or [""]
    step = CHUNK_LINES - OVERLAP
    starts = range(0, max(len(lines) - OVERLAP, 1), step)
    return [f"{path}\n" + "\n".join(lines[s:s + CHUNK_LINES]) for s in starts][:MAX_CHUNKS]


def issue_text(case: dict) -> str:
    return f"{case['title']}\n{case['body']}"[:2000]


class EmbeddingIndex:
    """`encode(list[str]) -> array` must return one L2-normalised row per string."""

    def __init__(self, snapshots: Snapshots, encode, cache_dir: str | None = None):
        self.snapshots, self.encode, self.cache_dir = snapshots, encode, cache_dir
        self._vectors: dict[tuple[str, str], np.ndarray] = {}
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def vectors(self, path: str, blob: str) -> np.ndarray:
        key = (path, blob)
        if key not in self._vectors:
            name = f"{blob}-{path.replace('/', '__')}"[:180] + ".npy"
            cached = os.path.join(self.cache_dir, name) if self.cache_dir else None
            if cached and os.path.exists(cached):
                self._vectors[key] = np.load(cached)
            else:
                text = self.snapshots.texts([blob])[blob]
                self._vectors[key] = np.asarray(self.encode(chunks(path, text)), dtype=np.float32)
                if cached:
                    np.save(cached, self._vectors[key])
        return self._vectors[key]

    def rank(self, case: dict) -> list[str]:
        query = np.asarray(self.encode([QUERY_PREFIX + issue_text(case)]), dtype=np.float32)[0]
        files = self.snapshots.files(case["base"])
        scores = {path: float(np.max(self.vectors(path, blob) @ query)) for path, blob in files.items()}
        return sorted(scores, key=lambda path: (-scores[path], path))


def hybrid(index: EmbeddingIndex, case: dict) -> list[str]:
    return fuse(content_and_path(index.snapshots, case), index.rank(case))


def rerank(index: EmbeddingIndex, score_pairs, case: dict, depth: int = 20) -> list[str]:
    """Re-order the top `depth` hybrid results by each file's best-matching chunk."""
    ranked = hybrid(index, case)
    files = index.snapshots.files(case["base"])
    query_vector = np.asarray(index.encode([QUERY_PREFIX + issue_text(case)]), dtype=np.float32)[0]
    head, passages = ranked[:depth], []
    for path in head:
        text = index.snapshots.texts([files[path]])[files[path]]
        passages.append(chunks(path, text)[int(np.argmax(index.vectors(path, files[path]) @ query_vector))])
    scores = dict(zip(head, score_pairs([(issue_text(case), passage) for passage in passages])))
    reordered = sorted(head, key=lambda path: (-float(scores[path]), path))
    return reordered + ranked[depth:]


def load_models():
    from sentence_transformers import CrossEncoder, SentenceTransformer

    embedder, reranker = SentenceTransformer(EMBED_MODEL), CrossEncoder(RERANK_MODEL)
    return (lambda texts: embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            lambda pairs: reranker.predict(pairs, show_progress_bar=False))
