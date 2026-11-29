"""Compare retrieval with and without the LLM agent on a sample of cases. Resumable: rerun to continue."""
import argparse
import json
import os

from .agent import TOOLS, run_agent
from .evaluate import split
from .llm import LLMError, client_from_env
from .metrics import summarize
from .repo import Snapshots
from .retrieve import content_and_path
from .significance import METRICS, bootstrap


def sample(cases: list[dict], size: int) -> list[dict]:
    """Evenly spaced over time, so the choice is fixed before any result is seen."""
    if size >= len(cases):
        return cases
    return [cases[i * len(cases) // size] for i in range(size)]


def evaluate(cases: list[dict], snapshots: Snapshots, retrieve, complete, log_path: str) -> dict:
    done = {}
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as handle:
            done = {row["issue"]: row for row in map(json.loads, handle)}
    with open(log_path, "a", encoding="utf-8") as log:
        for number, case in enumerate(cases, 1):
            if case["issue"] in done:
                continue
            ranked = retrieve(case)
            result = run_agent(snapshots, case, ranked, complete)
            row = {"issue": case["issue"], "retriever": ranked[:10], "agent": result["ranked"][:10],
                   "evidence": result["evidence"], "steps": result["steps"], "answered": result["answered"], "rejected": result["rejected"]}
            done[case["issue"]] = row
            log.write(json.dumps(row) + "\n")
            log.flush()
            status = "answered" if result["answered"] else "NO ANSWER"
            print(f"  {number}/{len(cases)} issue #{case['issue']} {status}", flush=True)
            if not result["answered"] and result["rejected"]:
                print(f"    last rejected reply: {result['rejected'][-1]}", flush=True)
    return report([(done[c["issue"]], c["files"]) for c in cases if c["issue"] in done])


def report(rows: list[tuple[dict, list[str]]]) -> dict:
    result: dict = {"n": len(rows)}
    for name in ("retriever", "agent"):
        result[name] = {k: round(v, 3) for k, v in summarize([(row[name], gold) for row, gold in rows]).items()}
    for name, metric in METRICS.items():
        differences = [metric(row["agent"], gold) - metric(row["retriever"], gold) for row, gold in rows]
        mean, low, high = bootstrap(differences)
        result.setdefault("agent_minus_retriever", {})[name] = {
            "mean": round(mean, 3), "ci95": [round(low, 3), round(high, 3)],
            "better": sum(d > 0 for d in differences), "worse": sum(d < 0 for d in differences)}
    quotes = [item["verified"] for row, _ in rows for item in row["evidence"]]
    result["answered"] = sum(row["answered"] for row, _ in rows)
    result["quotes"] = len(quotes)
    result["quotes_verified"] = sum(quotes)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="../dora")
    parser.add_argument("--split", choices=("dev", "test"), default="dev", help="tune on dev; report test once")
    parser.add_argument("--sample", type=int, default=30, help="number of cases")
    parser.add_argument("--retriever", choices=("bm25", "hybrid"), default="hybrid")
    args = parser.parse_args()
    complete = client_from_env(tools=TOOLS)
    if complete is None:
        raise SystemExit("Set GROQ_API_KEY or GEMINI_API_KEY first.")
    with open("data/cases.jsonl", encoding="utf-8") as handle:
        dev, test = split([json.loads(line) for line in handle])
    cases = sample(dev if args.split == "dev" else test, args.sample)
    snapshots = Snapshots(args.repo)
    if args.retriever == "hybrid":
        from .semantic import EmbeddingIndex, hybrid, load_models

        index = EmbeddingIndex(snapshots, load_models()[0], ".cache/embeddings")
        retrieve = lambda case: hybrid(index, case)
    else:
        retrieve = lambda case: content_and_path(snapshots, case)
    stem = f"results/agent_{args.split}_{args.retriever}_{complete.model.replace('/', '-')}"
    try:
        result = evaluate(cases, snapshots, retrieve, complete, f"{stem}.jsonl")
    except LLMError as error:
        raise SystemExit(f"Stopped: {error}\nFinished cases are saved. Run the same command later to continue.")
    result["model"] = complete.model
    print(json.dumps(result, indent=2))
    with open(f"{stem}.json", "w") as out:
        json.dump(result, out, indent=2)


if __name__ == "__main__":
    main()
