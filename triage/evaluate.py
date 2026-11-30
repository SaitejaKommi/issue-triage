"""Evaluate retrieval methods. The newest 30% of issues are held out as the test split."""
import json
import time
from collections import Counter

from .dataset import SOURCE_SUFFIXES, git
from .metrics import summarize
from .repo import Snapshots
from .retrieve import (content_and_path, content_bm25, content_path_history, history_bm25, localize, named_files,
                       path_bm25)

TEST_FRACTION = 0.3


def split(cases: list[dict]) -> tuple[list[dict], list[dict]]:
    ordered = sorted(cases, key=lambda case: case["created_at"])
    cut = int(len(ordered) * (1 - TEST_FRACTION))
    return ordered[:cut], ordered[cut:]


def most_changed(snapshots: Snapshots, case: dict) -> list[str]:
    """Sanity baseline: ignore the issue, rank files by past change count."""
    log = git(snapshots.repo_dir, "log", "--first-parent", "-m", "--name-only", "--format=", case["base"])
    counts = Counter(line for line in log.splitlines() if line.endswith(SOURCE_SUFFIXES))
    return sorted(snapshots.files(case["base"]), key=lambda path: (-counts[path], path))


def filenames_only(snapshots: Snapshots, case: dict) -> list[str]:
    """What reading the issue gives you without any search: the files it names."""
    return named_files(case, snapshots.files(case["base"]))


METHODS = {"filenames_in_issue": filenames_only, "localize": localize,
           "most_changed_files": most_changed, "bm25_path": path_bm25, "bm25_content": content_bm25,
           "bm25_content_plus_path": content_and_path,
           "bm25_history": history_bm25, "bm25_content_path_history": content_path_history}


def main(repo_dir: str = "../dora", cases_path: str = "data/cases.jsonl", out: str = "results/baseline.json") -> None:
    with open(cases_path, encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle]
    dev, test = split(cases)
    snapshots = Snapshots(repo_dir)
    report = {"repo_commit": git(repo_dir, "rev-parse", "HEAD").strip(), "cases": len(cases), "dev": len(dev), "test": len(test), "methods": {}}
    for name, method in METHODS.items():
        report["methods"][name] = {}
        for split_name, subset in (("dev", dev), ("test", test)):
            runs, latencies = [], []
            for case in subset:
                started = time.perf_counter()
                runs.append((method(snapshots, case), case["files"]))
                latencies.append(time.perf_counter() - started)
            result = {k: round(v, 3) for k, v in summarize(runs).items()}
            result["p95_seconds"] = round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2)
            report["methods"][name][split_name] = result
            print(f"{name:24} {split_name:4} {result}", flush=True)
    with open(out, "w") as handle:
        json.dump(report, handle, indent=2)


if __name__ == "__main__":
    main()
