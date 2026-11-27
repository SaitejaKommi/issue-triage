"""Fail CI if retrieval quality drops below the recorded floor."""
import json
import sys

FLOORS = {"recall@5": 0.65, "recall@10": 0.76, "mrr": 0.76}


def check(report: dict, method: str = "bm25_content_plus_path") -> list[str]:
    scores = report["methods"][method]["test"]
    return [f"{name}: {scores[name]} < {floor}" for name, floor in FLOORS.items() if scores[name] < floor]


if __name__ == "__main__":
    with open(sys.argv[1]) as handle:
        failures = check(json.load(handle))
    print("\n".join(failures) or "retrieval quality OK")
    sys.exit(bool(failures))
