# issue-triage

[![ci](https://github.com/SaitejaKommi/issue-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/SaitejaKommi/issue-triage/actions/workflows/ci.yml)

Given a [dora-rs](https://github.com/dora-rs/dora) issue, rank the source files most likely to need changing. Use it as a starting point when triaging an issue or looking for where to begin a fix.

This is an independent project, not an official dora-rs tool.

**Live demo:** https://issue-triage-yp3g.onrender.com (free hosting, so the first load after a quiet spell is slow).

- **Input:** an issue number, or a title and body.
- **Output:** a ranked list of files, why each is listed, the lines to look at, and earlier fixed issues with similar text. Web page or JSON API.
- **Default method:** BM25 over file contents and paths, plus the file and symbol names the issue mentions. No model, no API key.
- **Closed issues** are searched against the code from before they were filed, so the fix is not in the results.
- **Optional:** embeddings (hybrid retrieval) and an LLM agent that reads files and quotes the lines behind each pick.

## Quick start

Needs Python 3.11 or newer and git.

```bash
git clone https://github.com/SaitejaKommi/issue-triage
git clone https://github.com/dora-rs/dora
cd issue-triage
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
DORA_REPO=../dora python -m uvicorn triage.api:app  # PowerShell: $env:DORA_REPO="..\dora" first
```

Open http://localhost:8000. Or with Docker:

```bash
docker build -t issue-triage .
docker run -p 8000:8000 issue-triage
```

```bash
curl -X POST http://localhost:8000/api/triage \
  -H 'content-type: application/json' \
  -d '{"title": "daemon does not stop a node"}'
```

Configuration and the full API are in [docs/api.md](docs/api.md).

## How well does it work?

Measured on dora-rs history: the answer for an issue is the set of source files changed by the pull request that closed it, searched in the repository as it was when the issue was filed.

On the newest 125 of 414 issues:

| Method | hit@5 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| Most-changed files (ignores the issue) | 0.216 | 0.069 | 0.081 | 0.141 |
| Only the filenames written in the issue | 0.808 | 0.569 | 0.572 | 0.757 |
| BM25 | 0.920 | 0.667 | 0.776 | 0.779 |
| Hybrid (BM25 + embeddings) | 0.920 | 0.682 | 0.788 | 0.811 |
| **BM25 + names (default)** | 0.936 | 0.707 | 0.800 | 0.838 |

In words: for 94% of these issues, at least one file that was later changed is in the top 5.

Read these before relying on it:

- **Most issues name a file.** 104 of the 125 mention the name of a changed file, and reading those names alone gets a long way. Search mostly adds the rest of the list (recall@10 0.800 against 0.572).
- **Vague issues are still weak.** For the 21 that name no changed file, recall@5 is 0.413 and MRR 0.513.
- **Embeddings did not clearly help.** The gain over BM25 is not statistically significant.
- **The agent did not clearly help either.** On 30 issues its MRR was 0.873 against 0.797 for hybrid retrieval, not statistically significant, and it gave no answer on 12.

Full tables, method and negative results: [docs/evaluation.md](docs/evaluation.md).

## How it works

```
issue ──► BM25 on file contents ─────┐
      ├─► BM25 on file paths ────────┤
      ├─► files the issue names ─────┼─► weighted rank fusion ──► ranked files
      └─► files defining its symbols ┘
                   optional: embeddings instead of the two name signals
                   optional: LLM agent reads the top files, re-orders them, quotes lines
```

| Path | What it holds |
|---|---|
| `triage/bm25.py`, `retrieve.py`, `semantic.py` | Retrieval methods |
| `triage/repo.py` | Reads files from any commit with git |
| `triage/agent.py`, `llm.py` | The agent and the LLM client |
| `triage/service.py`, `api.py`, `static/` | Web app |
| `triage/explain.py`, `related.py` | Excerpts and earlier similar issues |
| `triage/fetch.py`, `dataset.py` | Build the evaluation data |
| `triage/evaluate*.py`, `analyze.py`, `significance.py`, `gate.py` | Evaluation and the CI quality gate |
| `data/cases.jsonl` | 414 issues with the files their fixes changed |
| `results/` | Recorded results |
| `tests/` | Tests, no network or model downloads |

## Limitations

- dora-rs only. The issue lookup and the data scripts have the repository name built in.
- Open issues are searched in the checkout the server started with; restart after updating dora.
- The Docker image searches a fixed dora commit; see [docs/api.md](docs/api.md#docker) to change it.
- Cannot suggest files that do not exist yet.
- Searches Rust, Python, C and C++ files only.

## Contributing and feedback

Bug reports, wrong rankings and ideas are welcome: open an issue. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[Apache-2.0](LICENSE). `data/cases.jsonl` contains issue titles and bodies written by dora-rs users, collected from GitHub.
