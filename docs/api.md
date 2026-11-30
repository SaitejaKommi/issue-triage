# Running the service

## Configuration

All settings are environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `DORA_REPO` | `../dora` | Path to a dora git checkout. The Docker image sets `/dora`. |
| `RETRIEVER` | `bm25` | `hybrid` adds embeddings. Needs `requirements-ml.txt`; the first start embeds every file and is slow on CPU. |
| `GROQ_API_KEY` or `GEMINI_API_KEY` | unset | Enables the agent. |
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | unset | Any other OpenAI-compatible API. `LLM_MODEL` also overrides the default model. |
| `GITHUB_TOKEN` | unset | Raises GitHub's rate limit for issue lookups. |

Never put keys in the repository.

## Endpoints

Interactive OpenAPI documentation is served at `/docs`.

### `GET /health`

```json
{"status": "ok", "commit": "33230f4089f6ef5154271ed78eb3b02c5fdc8f6e", "method": "bm25", "agent": false}
```

`commit` is the dora commit being searched. `agent` says whether an LLM key is configured.

### `POST /api/triage`

| Field | Type | Notes |
|---|---|---|
| `issue` | integer | A dora-rs/dora issue number. Replaces `title` and `body`. |
| `title` | string, up to 300 characters | Required without `issue`. |
| `body` | string, up to 20,000 characters | Optional. |
| `agent` | boolean | Default `false`. |

Response (first of 10 files shown):

```json
{
  "title": "daemon does not stop a node",
  "commit": "33230f4089f6ef5154271ed78eb3b02c5fdc8f6e",
  "commit_date": "2026-11-26",
  "notice": null,
  "method": "bm25",
  "agent": false,
  "note": null,
  "files": [
    {
      "path": "binaries/daemon/src/node_exit.rs",
      "named": false,
      "defines": [],
      "matches": "...numbered excerpts...",
      "evidence": null
    }
  ],
  "related": [{"issue": 1234, "title": "...", "files": ["..."]}]
}
```

`commit` is the code that was searched. For a closed issue (looked up by number) it is the commit from before the issue was filed, and `notice` says so. Pasted text always searches the current checkout. `named` and `defines` say why a file moved up. `related` lists earlier fixed issues with similar text and does not affect the ranking. Pull request numbers are refused with 422. Issue lookups are cached for 10 minutes.

When the agent answers, its picks come first and carry `evidence`: `path`, `quote`, `reason`, `line` and `verified`. `verified: false` means the quote is not in that file; do not trust that explanation. `note` explains any fallback to plain retrieval.

| Status | When |
|---|---|
| 404 | The issue number does not exist |
| 422 | Missing title and issue number, or a field out of range |
| 429 | More than 3 agent requests in a minute (shared by all users) |
| 502 | GitHub or the LLM provider failed |

## Docker

The image includes dora's history up to the pinned commit, which closed issues need. With a shallow checkout the response warns that the fix may already be in the code.

```bash
docker build -t issue-triage .                                     # BM25
docker build -t issue-triage --build-arg DORA_SHA=<commit> .       # search a newer dora commit
docker build -t issue-triage --build-arg ML=1 . && \
docker run -p 8000:8000 -e RETRIEVER=hybrid issue-triage           # hybrid, much larger image
```

CI builds and smoke-tests the BM25 image. The `ML=1` image is not tested in CI.

## Before exposing it publicly

- There is no authentication.
- With an LLM key set, any visitor can spend your quota, limited only to 3 agent requests a minute. Leave the key unset on a public demo.
- Issue text is untrusted. The agent can only read files in the snapshot, and the page renders everything as plain text.
- Agent requests send issue text and source excerpts to the LLM provider.
