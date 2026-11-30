# Evaluation

## Method

- **Labels:** files changed by merged PRs that close the issue with `fixes/closes/resolves #N`. Only source files that existed when the issue was filed; issues with more than 10 such files are dropped.
- **No future code:** each issue is searched against the repository snapshot at the time it was filed.
- **Split:** by date. Oldest 70% is dev, newest 30% is test. The dev split was used to choose the pipeline; no model was trained.
- **Metrics:** hit@5 (any changed file in the top 5), recall@5 and recall@10 (share of changed files found), MRR (mean of 1 / rank of the first changed file).

## Known weaknesses of the data

- Issue text is fetched as it is today, so edits made after the fix could leak information.
- Linked PRs may include unrelated changes; unlinked fixes are missed.
- Newly created files cannot be predicted.
- One repository only.

## Current default: BM25 plus the names in the issue

Test split (newest 125 of 414 issues). Two signals are added to the BM25 fusion with weight 0.3: files whose name the issue mentions, and files defining a function or type it mentions.

| Method | hit@5 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| Only the filenames written in the issue | 0.808 | 0.569 | 0.572 | 0.757 |
| BM25 (contents + paths) | 0.920 | 0.667 | 0.776 | 0.779 |
| **BM25 + names** | **0.936** | **0.707** | **0.800** | **0.838** |

Paired bootstrap against BM25 (10,000 resamples, 95% interval): recall@5 +0.039 (0.004 to 0.077), recall@10 +0.023 (0.006 to 0.043), MRR +0.059 (0.022 to 0.097).

Treat these intervals with some caution. The weights were chosen on dev, but the test split had already been used to try other variants (below) before this one was run on it, so it is not a fresh held-out set.

On the 21 issues naming no changed file the result is mixed: MRR 0.407 to 0.513, recall@5 0.437 to 0.413.

Tried and left out:

- **Co-change history** (files often committed together with the top candidates): lowered dev scores on issues without filenames.
- **Similar past issues** as a ranking signal: helped slightly on dev and not on test. Still shown as a lead beside the results. On test, one of the top 3 shares a changed file with the actual fix for 70 of 125 issues.

## BM25 baselines (same split)

| Method | hit@5 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| Most-changed files (ignores the issue) | 0.216 | 0.069 | 0.081 | 0.141 |
| BM25 on file paths | 0.752 | 0.480 | 0.567 | 0.581 |
| BM25 on file contents | 0.824 | 0.593 | 0.683 | 0.719 |
| Contents + paths (reciprocal rank fusion) | 0.920 | 0.667 | 0.776 | 0.779 |

### Negative result: commit history

Describing each file by the messages of earlier commits that touched it scored recall@5 0.314 alone. Adding it to the fusion lowered test recall@5 from 0.667 to 0.586 (dev 0.702 to 0.656), so it is not the default.

### Read this before quoting the numbers

104 of the 125 test issues mention the name of a file that the fix changed.

| Test subset (current default) | n | recall@5 | MRR |
|---|---|---|---|
| Issue names a changed file | 104 | 0.766 | 0.904 |
| Issue names none | 21 | 0.413 | 0.513 |

The second row is the harder, more realistic problem, and the sample is small.

## Embeddings and reranking

Measured against plain BM25, before the name signals were added. The agent results below also use that earlier ranking.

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

Models: `BAAI/bge-small-en-v1.5` (embeddings) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker). Files are split into 60-line chunks (first 20 per file).

## Agent

The agent gets the top 10 retrieved files with a few matching lines each, may read 40 lines at a time (at most 4 reads, then one fresh call that must answer), and returns up to 5 files with one quoted line each. Every quote is checked against the source; quotes that are not in the file are marked. Its only actions are reading files in the snapshot, because issue text is untrusted.

Configuration is in [api.md](api.md).

On Groq's free tier (200,000 tokens a day) the 30 cases took several days.

### Results

30 test issues, evenly spaced over time and fixed before any result was seen; `openai/gpt-oss-120b` on top of hybrid retrieval. The issues date from 25 September to 20 November 2026, after this model was released (August 2025), so it was not trained on their fixes. Unanswered cases keep the retrieval ranking and are included.

| Method | hit@5 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| Hybrid retrieval | 0.900 | 0.671 | 0.737 | 0.797 |
| Hybrid + agent | 0.933 | 0.679 | 0.740 | 0.873 |

- **Not significant.** MRR improved on 3 issues, was unchanged on 27 and worse on none (+0.076; paired bootstrap 95% interval 0.000 to 0.169). A two-sided sign test on 3 wins and 0 losses gives p = 0.25. The first-ranked file was correct on 25 issues against 22.
- **No answer on 12 of 30.** 11 asked for a `search` tool that did not exist; 1 still asked to read on its final call.
- **Quotes:** 13 of 21 passed the check used during the run. Of the other 8, 2 were real code split differently across lines (the check has since been fixed) and 6 were not in the cited file.
- **Do not compare answered cases alone:** the model may answer more often on easier issues.

Per-case output is in `results/agent_test_hybrid_openai-gpt-oss-120b.jsonl`.

## Reproducing

The evaluation scripts expect dora at `../dora`, checked out at the commit used for the recorded results:

```bash
git clone https://github.com/dora-rs/dora ../dora
git -C ../dora checkout 33230f4089f6ef5154271ed78eb3b02c5fdc8f6e
pip install -r requirements-dev.txt
python -m triage.evaluate        # BM25 baselines, from data/cases.jsonl
python -m triage.analyze         # the file-name breakdown

pip install -r requirements-ml.txt
python -m triage.evaluate_semantic --split test     # also --repo <path>
python -m triage.significance                       # also --repo <path>
python -m triage.evaluate_agent --split test --sample 30   # needs an LLM key; also --repo <path>
```

To rebuild the data: `GITHUB_TOKEN=... python -m triage.fetch && python -m triage.dataset`
