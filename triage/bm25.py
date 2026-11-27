"""Small BM25 implementation with a code-aware tokenizer."""
import math
import re
from collections import Counter

WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b|_)|[A-Z]?[a-z]+|[A-Z]+|\d+")


def tokenize(text: str) -> list[str]:
    """Keep whole identifiers and also split snake_case / CamelCase."""
    tokens = []
    for word in WORD.findall(text):
        lowered = word.lower()
        if len(lowered) > 1:
            tokens.append(lowered)
        parts = [part.lower() for part in PARTS.findall(word)]
        if len(parts) > 1:
            tokens.extend(part for part in parts if len(part) > 1)
    return tokens


class BM25:
    def __init__(self, documents: dict[str, Counter], k1: float = 1.2, b: float = 0.75):
        self.documents, self.k1, self.b = documents, k1, b
        self.lengths = {name: sum(counts.values()) for name, counts in documents.items()}
        self.average = sum(self.lengths.values()) / max(len(documents), 1) or 1.0
        self.df = Counter(term for counts in documents.values() for term in counts)

    def scores(self, query: list[str]) -> dict[str, float]:
        total = len(self.documents)
        result = dict.fromkeys(self.documents, 0.0)
        for term in sorted(set(query)):
            df = self.df.get(term)
            if not df:
                continue
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
            for name, counts in self.documents.items():
                if tf := counts.get(term):
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[name] / self.average)
                    result[name] += idf * tf * (self.k1 + 1) / (tf + norm)
        return result

    def rank(self, query: list[str]) -> list[str]:
        scores = self.scores(query)
        return sorted(scores, key=lambda name: (-scores[name], name))
