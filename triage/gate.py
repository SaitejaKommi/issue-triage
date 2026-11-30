"""Fail CI if retrieval quality drops below the recorded floor."""
import json
import sys

FLOORS = {"recall@5": 0.69, "recall@10": 0.78, "mrr": 0.82}


def check(report: dict, method: str = "localize") -> list[str]:
    scores = report["methods"][method]["test"]
    return [f"{name}: {scores[name]} < {floor}" for name, floor in FLOORS.items() if scores[name] < floor]


if __name__ == "__main__":
    with open(sys.argv[1]) as handle:
        failures = check(json.load(handle))
    print("\n".join(failures) or "retrieval quality OK")
    sys.exit(bool(failures))
