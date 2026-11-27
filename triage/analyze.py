"""How much of the score comes from issues that already name a file the fix touched?"""
import json
import os

from .evaluate import split
from .metrics import summarize
from .repo import Snapshots
from .retrieve import content_and_path


def names_a_gold_file(case: dict) -> bool:
    text = f"{case['title']}\n{case['body']}"
    return any(os.path.basename(path) in text for path in case["files"])


def main(repo_dir: str = "../dora") -> None:
    with open("data/cases.jsonl", encoding="utf-8") as handle:
        _, test = split([json.loads(line) for line in handle])
    snapshots = Snapshots(repo_dir)
    report = {}
    for label, wanted in (("names_a_changed_file", True), ("names_none", False)):
        subset = [case for case in test if names_a_gold_file(case) is wanted]
        scores = summarize([(content_and_path(snapshots, case), case["files"]) for case in subset])
        report[label] = {"n": len(subset), **{k: round(v, 3) for k, v in scores.items()}}
        print(label, report[label])
    with open("results/leakage_check.json", "w") as out:
        json.dump(report, out, indent=2)


if __name__ == "__main__":
    main()
