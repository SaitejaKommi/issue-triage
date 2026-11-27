# issue-triage

Given a new GitHub issue, rank the source files most likely to need changing. Evaluated on the history of [dora-rs](https://github.com/dora-rs/dora).

**Status:** BM25, embedding, hybrid and reranked retrieval are measured. Hybrid (BM25 + embeddings) was chosen on dev, but its test gain over BM25 is not statistically significant. The agent, API and web page are built and tested with a stand-in model; the agent has not been measured with a real LLM yet.

## Results (test split: newest 125 of 414 issues)

| Method | hit@5 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| Most-changed files (ignores the issue) | 0.216 | 0.069 | 0.081 | 0.141 |
| BM25 on file paths | 0.752 | 0.480 | 0.567 | 0.581 |
| BM25 on file contents | 0.824 | 0.593 | 0.683 | 0.719 |
| Contents + paths (reciprocal rank fusion) | **0.920** | **0.667** | **0.776** | **0.779** |

### Negative result: commit history

Describing each file by the messages of earlier commits that touched it scored recall@5 0.314 alone. Adding it to the fusion lowered test recall@5 from 0.667 to 0.586 (dev 0.702 to 0.656), so it is not the default.

### Read this before quoting the numbers

104 of the 125 test issues mention the name of a file that the fix changed.

| Test subset (fused method) | n | recall@5 | MRR |
|---|---|---|---|
| Issue names a changed file | 104 | 0.714 | 0.854 |
| Issue names none | 21 | 0.437 | 0.407 |

The second row is the harder, more realistic problem, and the sample is small.

## How it is evaluated

- **Labels:** files changed by merged PRs that close the issue with `fixes/closes/resolves #N`. Only source files that existed when the issue was filed; issues with more than 10 such files are dropped.
- **No future code:** each issue is searched against the repository snapshot at the time it was filed.
- **Split:** by date. Oldest 70% is dev, newest 30% is test. The dev split was used to choose the pipeline; no model was trained.

## Limitations

- Issue text is fetched as it is today, so edits made after the fix could leak information.
- Linked PRs may include unrelated changes; unlinked fixes are missed.
- Newly created files cannot be predicted.
- One repository only.

## Run

```bash
git clone https://github.com/dora-rs/dora ../dora
git -C ../dora checkout 33230f4089f6ef5154271ed78eb3b02c5fdc8f6e
python -m triage.evaluate          # uses the committed data/cases.jsonl
python -m triage.analyze           # the file-name breakdown
pip install pytest && python -m pytest
```

To rebuild the data: `GITHUB_TOKEN=... python -m triage.fetch && python -m triage.dataset`

## Embeddings and reranking

Test split (125 issues). The pipeline was chosen on dev before this run.

| Method | hit@5 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| BM25 (contents + paths) | 0.920 | 0.667 | 0.776 | 0.779 |
| Embeddings | 0.888 | 0.624 | 0.715 | 0.749 |
| **Hybrid** | **0.920** | **0.682** | **0.788** | **0.811** |
| Hybrid + cross-encoder reranker | 0.816 | 0.521 | 0.687 | 0.590 |

Test issues that name no changed file (21 issues, a small sample):

| Method | hit@5 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| BM25 (contents + paths) | 0.667 | 0.437 | 0.544 | 0.407 |
| Hybrid | 0.714 | 0.460 | 0.537 | 0.575 |

**Hybrid's gain over BM25 is not statistically significant.** Paired bootstrap over the 125 test issues (10,000 resamples, 95% interval):

| Metric | Hybrid minus BM25 | 95% interval |
|---|---|---|
| recall@5 | +0.015 | -0.034 to +0.063 |
| recall@10 | +0.011 | -0.026 to +0.048 |
| MRR | +0.032 | -0.020 to +0.083 |

Every interval includes zero, so this data does not show that adding embeddings helps. BM25 is much cheaper and is the web app's default. The hard subset (21 issues) was not tested separately.

Dev split (289 issues):

| Method | hit@5 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| BM25 (contents + paths) | 0.844 | 0.702 | 0.806 | 0.701 |
| Embeddings | 0.810 | 0.658 | 0.767 | 0.642 |
| **Hybrid** | **0.882** | **0.733** | **0.838** | **0.733** |
| Hybrid + cross-encoder reranker | 0.689 | 0.536 | 0.684 | 0.498 |

**Decision (made on dev, before running test):** keep hybrid and drop the reranker. A possible reason for the drop is that the reranker was trained on web search passages, not code; this has not been verified.

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt
python -m triage.evaluate_semantic --limit 5      # quick trial
python -m triage.evaluate_semantic                # dev split
python -m triage.evaluate_semantic --split test   # once, after choices are fixed
```

Models: `BAAI/bge-small-en-v1.5` (embeddings) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker). Files are split into 60-line chunks (first 20 per file).

## Web app

```bash
pip install -r requirements.txt
python -m uvicorn triage.api:app            # then open http://localhost:8000
```

Set `DORA_REPO` to your dora checkout (default `../dora`). `RETRIEVER=hybrid` needs `requirements-ml.txt`; the default is BM25. `GET /health` and `POST /api/triage` (`{"issue": 123}` or `{"title": "...", "body": "..."}`, plus `"agent": true`).

```bash
docker build -t issue-triage . && docker run -p 8000:8000 issue-triage
```

## Agent

The agent gets the top 10 retrieved files with a few matching lines each, may read 40 lines at a time (at most 4 reads, then one fresh call that must answer), and returns up to 5 files with one quoted line each. Every quote is checked against the source; quotes that are not in the file are marked. Its only actions are reading files in the snapshot, because issue text is untrusted.

Set `GROQ_API_KEY` or `GEMINI_API_KEY` (or `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` for another OpenAI-compatible API). Never commit a key.

```bash
python -m triage.evaluate_agent --sample 3                   # check it works (dev)
python -m triage.evaluate_agent --split test --sample 30     # once; rerun to continue after a quota stop
python -m triage.significance                                # hybrid vs BM25 on test, paired bootstrap
```

A case uses roughly 9,000 input tokens when the agent reads three times (estimated from prompt length), so free tiers may need more than one day.

## Next

1. Measure the agent against retrieval alone on the same cases.
2. Live demo.
3. Feedback from maintainers.
