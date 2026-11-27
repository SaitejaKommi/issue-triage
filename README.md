# issue-triage

Given a new GitHub issue, rank the source files most likely to need changing. Evaluated on the history of [dora-rs](https://github.com/dora-rs/dora).

**Status:** keyword baseline and evaluation are measured. Embedding and reranking code is written and tested with stand-in models, but **has not been run with real models yet**. The agent and API are not built.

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
- **Split:** by date. Oldest 70% is dev, newest 30% is test. No parameters were tuned.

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

## Embeddings and reranking (results pending)

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-ml.txt
python -m triage.evaluate_semantic --limit 5      # quick trial
python -m triage.evaluate_semantic                # dev split
python -m triage.evaluate_semantic --split test   # once, after choices are fixed
```

Models: `BAAI/bge-small-en-v1.5` (embeddings) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker). Files are split into 60-line chunks (first 20 per file).

## Next

1. Run the embedding and reranking comparison, especially on the 21 hard cases.
2. Decide which pipeline to keep.
3. An agent that reads candidate files and cites evidence.
4. API, container and live demo.
