"""Compare BM25 with embeddings, hybrid and reranked retrieval. Needs requirements-ml.txt."""
import argparse
import json

from .analyze import names_a_gold_file
from .evaluate import split
from .metrics import summarize
from .repo import Snapshots
from .retrieve import content_and_path
from .semantic import EmbeddingIndex, hybrid, load_models, rerank


def run(cases: list[dict], snapshots: Snapshots, encode, score_pairs, cache_dir: str | None = None) -> dict:
    index = EmbeddingIndex(snapshots, encode, cache_dir)
    methods = {"bm25": lambda c: content_and_path(snapshots, c), "embeddings": index.rank,
               "hybrid": lambda c: hybrid(index, c), "hybrid_reranked": lambda c: rerank(index, score_pairs, c)}
    report = {}
    for name, method in methods.items():
        runs = []
        for number, case in enumerate(cases, 1):
            runs.append((method(case), case["files"]))
            if number % 10 == 0:
                print(f"  {name}: {number}/{len(cases)}", flush=True)
        report[name] = {"n": len(cases), **{k: round(v, 3) for k, v in summarize(runs).items()}}
        hard = [result for result, case in zip(runs, cases) if not names_a_gold_file(case)]
        if hard:
            report[name]["names_none"] = {"n": len(hard), **{k: round(v, 3) for k, v in summarize(hard).items()}}
        print(name, report[name], flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="../dora")
    parser.add_argument("--split", choices=("dev", "test"), default="dev", help="tune on dev; report test once")
    parser.add_argument("--limit", type=int, help="quick trial on the first N cases")
    args = parser.parse_args()
    with open("data/cases.jsonl", encoding="utf-8") as handle:
        dev, test = split([json.loads(line) for line in handle])
    cases = (dev if args.split == "dev" else test)[: args.limit]
    report = run(cases, Snapshots(args.repo), *load_models(), cache_dir=".cache/embeddings")
    with open(f"results/semantic_{args.split}.json", "w") as out:
        json.dump(report, out, indent=2)


if __name__ == "__main__":
    main()
