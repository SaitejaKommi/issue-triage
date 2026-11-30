"""Build (issue -> files changed by its fix) test cases from GitHub data and git history."""
import json
import re
import subprocess

CLOSES = re.compile(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s*:?\s+#(\d+)", re.IGNORECASE)
SOURCE_SUFFIXES = (".rs", ".py", ".c", ".cc", ".cpp", ".h", ".hpp")
MAX_FILES = 10


def git(repo_dir: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo_dir, *args], check=True, capture_output=True, encoding="utf-8", errors="replace").stdout


def closing_references(text: str) -> set[int]:
    return {int(number) for number in CLOSES.findall(text or "")}


def commits_by_pr(repo_dir: str) -> dict[int, str]:
    """Map PR number -> commit on the main line (squash '(#N)' or 'Merge pull request #N')."""
    found = {}
    for line in git(repo_dir, "log", "--first-parent", "--format=%H%x09%s").splitlines():
        sha, subject = line.split("\t", 1)
        match = re.search(r"\(#(\d+)\)$|^Merge pull request #(\d+)", subject)
        if match:
            found.setdefault(int(match.group(1) or match.group(2)), sha)
    return found


def build(repo_dir: str, issues: list[dict], prs: list[dict]) -> list[dict]:
    commits = commits_by_pr(repo_dir)
    by_issue: dict[int, list[int]] = {}
    for pr in prs:
        for number in closing_references(f"{pr['title']}\n{pr['body']}"):
            by_issue.setdefault(number, []).append(pr["number"])

    cases = []
    for issue in sorted(issues, key=lambda item: item["created_at"]):
        linked = [commits[n] for n in by_issue.get(issue["number"], []) if n in commits]
        if not linked:
            continue
        # Snapshot of the repository as it was when the issue was filed.
        base = git(repo_dir, "rev-list", "-1", "--first-parent", f"--before={issue['created_at']}", "HEAD").strip()
        if not base:
            continue
        existing = set(git(repo_dir, "ls-tree", "-r", "--name-only", base).splitlines())
        changed = set()
        for sha in linked:
            changed |= set(git(repo_dir, "diff", "--name-only", f"{sha}^1", sha).splitlines())
        gold = sorted(path for path in changed & existing if path.endswith(SOURCE_SUFFIXES))
        if 0 < len(gold) <= MAX_FILES:
            cases.append({"issue": issue["number"], "created_at": issue["created_at"], "title": issue["title"],
                          "body": issue["body"] or "", "base": base, "files": gold,
                          "closed_at": issue["closed_at"]})
    return cases


def main(repo_dir: str = "../dora", data: str = "data") -> None:
    with open(f"{data}/issues.json", encoding="utf-8") as i, open(f"{data}/prs.json", encoding="utf-8") as p:
        cases = build(repo_dir, json.load(i), json.load(p))
    with open(f"{data}/cases.jsonl", "w") as out:
        out.writelines(json.dumps(case) + "\n" for case in cases)
    print(f"{len(cases)} test cases")


if __name__ == "__main__":
    main()
