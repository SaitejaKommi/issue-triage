"""Ranking metrics for file localization."""


def recall_at(ranked: list[str], gold: list[str], k: int) -> float:
    return len(set(ranked[:k]) & set(gold)) / len(gold)


def hit_at(ranked: list[str], gold: list[str], k: int) -> float:
    return float(bool(set(ranked[:k]) & set(gold)))


def reciprocal_rank(ranked: list[str], gold: list[str]) -> float:
    return next((1 / position for position, path in enumerate(ranked, 1) if path in gold), 0.0)


def summarize(runs: list[tuple[list[str], list[str]]]) -> dict[str, float]:
    functions = {"hit@5": lambda r, g: hit_at(r, g, 5), "recall@5": lambda r, g: recall_at(r, g, 5),
                 "recall@10": lambda r, g: recall_at(r, g, 10), "mrr": reciprocal_rank}
    return {name: sum(f(r, g) for r, g in runs) / len(runs) for name, f in functions.items()}
