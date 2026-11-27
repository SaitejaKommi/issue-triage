"""Paired bootstrap: is hybrid's gain over BM25 larger than sampling noise? Reuses cached embeddings."""
import argparse
import json
import random

from .evaluate import split
from .metrics import recall_at, reciprocal_rank
from .repo import Snapshots
from .retrieve import content_and_path

METRICS = {"recall@5": lambda r, g: recall_at(r, g, 5), "recall@10": lambda r, g: recall_at(r, g, 10),
           "mrr": reciprocal_rank}


def bootstrap(differences: list[float], rounds: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high): 95% interval of the mean per-case difference."""
    rng, size = random.Random(seed), len(differences)
    means = sorted(sum(rng.choices(differences, k=size)) / size for _ in range(rounds))
    return sum(differences) / size, means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def main() -> None:
    from .semantic import EmbeddingIndex, hybrid, load_models

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="../dora")
    args = parser.parse_args()
    with open("data/cases.jsonl", encoding="utf-8") as handle:
        _, test = split([json.loads(line) for line in handle])
    snapshots = Snapshots(args.repo)
    index = EmbeddingIndex(snapshots, load_models()[0], ".cache/embeddings")
    pairs = []
    for number, case in enumerate(test, 1):
        pairs.append((content_and_path(snapshots, case), hybrid(index, case), case["files"]))
        if number % 10 == 0:
            print(f"  {number}/{len(test)}", flush=True)
    report = {}
    for name, metric in METRICS.items():
        mean, low, high = bootstrap([metric(new, gold) - metric(old, gold) for old, new, gold in pairs])
        report[name] = {"hybrid_minus_bm25": round(mean, 3), "ci95": [round(low, 3), round(high, 3)]}
    print(json.dumps(report, indent=2))
    with open("results/significance_test.json", "w") as out:
        json.dump(report, out, indent=2)


if __name__ == "__main__":
    main()
