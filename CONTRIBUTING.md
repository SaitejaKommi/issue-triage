# Contributing

## What helps most

- **A wrong ranking.** Open an issue with the dora issue number, what was returned and which files you expected.
- A `search` tool for the agent: most unanswered cases asked for one.
- Support for repositories other than dora-rs.

For anything larger than a small fix, open an issue first.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest
```

The tests need no network, API key or model download.

## Rules for retrieval and agent changes

1. Tune on the **dev** split only. Run **test** once, after the design is fixed.
2. The 30 test issues used for the agent have been seen. Measure a new agent version on other test issues.
3. Search each issue against its historical snapshot. Never let later code in.
4. Report results that do not help, too, and test whether a gain is larger than noise (`triage/significance.py`).

CI fails if BM25 test scores drop below the floors in `triage/gate.py`. Do not lower them to make a change pass.

## Adding a retrieval method

1. Write a function `(snapshots, case) -> list of file paths, best first` in `triage/retrieve.py`. `case` has `title`, `body` and `base` (a commit).
2. Add it to `METHODS` in `triage/evaluate.py`.
3. Add a test in `tests/`.
4. Include dev results in the pull request.

## Pull requests

- Keep each one to a single change, with a test.
- Run `python -m pytest` first.
- Never commit keys or `.env` files.

Contributions are accepted under the Apache-2.0 license.
