"""Download issues and merged pull requests via the GitHub search API."""
import json
import os
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta

API = "https://api.github.com/search/issues"


def _get(query: str, page: int) -> dict:
    url = f"{API}?{urllib.parse.urlencode({'q': query, 'per_page': 100, 'page': page, 'sort': 'created', 'order': 'asc'})}"
    headers = {"Accept": "application/vnd.github+json"}
    if token := os.getenv("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (403, 429, 502, 503):
                raise
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"GitHub search kept failing for {query!r}")


def _all(query: str, start: date, end: date):
    """Search is capped at 1000 results, so split date ranges until each fits."""
    ranged = f"{query} created:{start}..{end}"
    first = _get(ranged, 1)
    if first["total_count"] > 1000 and start < end:
        middle = start + (end - start) // 2
        yield from _all(query, start, middle)
        yield from _all(query, middle + timedelta(days=1), end)
        return
    items, page = first["items"], 1
    while len(items) < first["total_count"]:
        page += 1
        time.sleep(2)
        batch = _get(ranged, page)["items"]
        if not batch:
            break
        items += batch
    yield from items


def main(repo: str = "dora-rs/dora", out: str = "data") -> None:
    os.makedirs(out, exist_ok=True)
    for name, kind in (("issues", "is:issue"), ("prs", "is:pr is:merged")):
        rows = [
            {k: item.get(k) for k in ("number", "title", "body", "created_at", "closed_at")}
            for item in _all(f"repo:{repo} {kind}", date(2020, 1, 1), date.today())
        ]
        with open(f"{out}/{name}.json", "w") as handle:
            json.dump(rows, handle)
        print(name, len(rows))


if __name__ == "__main__":
    main()
