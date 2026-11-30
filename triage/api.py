"""HTTP API and web page. Run: python -m uvicorn triage.api:app"""
import json
import os
import time
import urllib.error
import urllib.request
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import TOOLS
from .llm import LLMError, client_from_env
from .service import Triager

GITHUB_REPO = "dora-rs/dora"
AGENT_PER_MINUTE = 3  # protects the LLM quota on a public demo
PAGE = Path(__file__).parent / "static" / "index.html"


class TriageRequest(BaseModel):
    title: str = Field("", max_length=300)
    body: str = Field("", max_length=20000)
    issue: int | None = Field(None, ge=1, le=10_000_000, description=f"{GITHUB_REPO} issue number")
    agent: bool = False


ISSUE_CACHE_SECONDS = 600  # repeat lookups should not spend GitHub's rate limit


def fetch_issue(number: int) -> dict:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "issue-triage/0.1"}
    if token := os.getenv("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(f"https://api.github.com/repos/{GITHUB_REPO}/issues/{number}", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise HTTPException(404, f"Issue #{number} not found") from None
        if error.code in (403, 429):
            raise HTTPException(502, "GitHub refused the issue lookup, probably its rate limit. "
                                     "Paste the title and details instead.") from None
        raise HTTPException(502, f"GitHub returned {error.code}") from None
    except (urllib.error.URLError, TimeoutError):
        raise HTTPException(502, "Could not reach GitHub") from None
    if "pull_request" in data:
        raise HTTPException(422, f"#{number} is a pull request, not an issue")
    return {"title": data.get("title") or "", "body": (data.get("body") or "")[:20000],
            "filed_at": data.get("created_at"), "closed": data.get("state") == "closed"}


def triager_from_env() -> Triager:
    repo = os.getenv("DORA_REPO", "../dora")
    index = None
    if os.getenv("RETRIEVER", "bm25") == "hybrid":
        from .repo import Snapshots
        from .semantic import EmbeddingIndex, load_models

        index = EmbeddingIndex(Snapshots(repo), load_models()[0], ".cache/embeddings")
    return Triager(repo, index, client_from_env(tools=TOOLS))


def create_app(make_triager=triager_from_env) -> FastAPI:
    state: dict = {}
    agent_calls: deque = deque()
    issues: dict[int, tuple[float, dict]] = {}

    def lookup(number: int) -> dict:
        cached = issues.get(number)
        if cached and time.monotonic() - cached[0] < ISSUE_CACHE_SECONDS:
            return cached[1]
        issue = fetch_issue(number)
        if len(issues) >= 500:
            issues.clear()
        issues[number] = (time.monotonic(), issue)
        return issue

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["triager"] = make_triager()
        print("Indexing the repository...", flush=True)
        state["triager"].warm()
        yield

    app = FastAPI(title="issue-triage", lifespan=lifespan)

    @app.get("/")
    def page():
        return FileResponse(PAGE)

    @app.get("/preview.png")
    def preview():  # the thumbnail shown when the page is linked
        return FileResponse(PAGE.with_name("preview.png"))

    @app.get("/health")
    def health():
        triager = state["triager"]
        return {"status": "ok", "commit": triager.commit, "method": triager.method, "agent": bool(triager.complete)}

    @app.post("/api/triage")
    def triage(request: TriageRequest):
        title, body, about = request.title.strip(), request.body, {}
        if request.issue:
            issue = lookup(request.issue)
            title, body = issue["title"], issue["body"]
            about = {"number": request.issue, "filed_at": issue["filed_at"], "closed": issue["closed"]}
        if not title:
            raise HTTPException(422, "Give an issue number or a title")
        triager = state["triager"]
        if request.agent and triager.complete:
            now = time.monotonic()
            while agent_calls and now - agent_calls[0] > 60:
                agent_calls.popleft()
            if len(agent_calls) >= AGENT_PER_MINUTE:
                raise HTTPException(429, "Agent limit reached. Wait a minute or turn the agent off.")
            agent_calls.append(now)
        try:
            result = triager.triage(title, body, request.agent, **about)
        except LLMError as error:
            print(f"LLM error: {error}", flush=True)
            raise HTTPException(502, "The LLM request failed. Turn the agent off or try later.") from None
        return {"title": title, **result}

    return app


app = create_app()
