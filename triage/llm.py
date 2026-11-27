"""Minimal client for any OpenAI-compatible chat API (Groq, Gemini, ...). Standard library only."""
import json
import os
import time
import urllib.error
import urllib.request

PROVIDERS = {
    "GROQ_API_KEY": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b"),
    "GEMINI_API_KEY": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.8-flash"),
}
MAX_WAIT = 90


class LLMError(RuntimeError):
    """The API could not be reached or refused the request (not a bad model answer)."""


class ChatClient:
    def __init__(self, base_url: str, api_key: str, model: str, attempts: int = 6, tools: list | None = None):
        self.base_url, self.api_key, self.model, self.attempts = base_url.rstrip("/"), api_key, model, attempts
        self.tools = tools
        self.force_tool: str | None = None  # name of the one tool the next call must use
        self.tokens = 0
        self.last_rejection = ""

    def __call__(self, messages: list[dict]) -> str:
        self.last_rejection = ""
        payload = {"model": self.model, "messages": messages, "temperature": 0}
        if self.tools:
            # When one tool is forced, it is also the only one offered.
            payload["tools"] = [t for t in self.tools
                                if not self.force_tool or t["function"]["name"] == self.force_tool]
            if self.force_tool:
                payload["tool_choice"] = {"type": "function", "function": {"name": self.force_tool}}
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=json.dumps(payload).encode(),
            # Some providers block urllib's default User-Agent.
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                     "User-Agent": "issue-triage/0.1"})
        for attempt in range(self.attempts):
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    body = json.load(response)
                self.tokens += (body.get("usage") or {}).get("total_tokens", 0)
                return self._reply(body["choices"][0])
            except urllib.error.HTTPError as error:
                text = error.read().decode(errors="replace")
                detail = text[:300]
                # The model produced output the provider rejected: a bad answer, not an outage.
                if error.code == 400 and ("tool_use_failed" in detail or "json_validate_failed" in detail):
                    # Keep what the model tried to say; it is often a usable action in tool-call form.
                    self.last_rejection = detail
                    return _failed_generation(text)
                if error.code not in (429, 500, 502, 503):
                    raise LLMError(f"HTTP {error.code}: {detail}") from None
                try:
                    wait = float(error.headers.get("retry-after") or 5 * (attempt + 1))
                except ValueError:
                    wait = 5 * (attempt + 1)
                if wait > MAX_WAIT:
                    raise LLMError(f"Rate limited for {wait:.0f}s (daily quota?): {detail}") from None
            except (urllib.error.URLError, TimeoutError) as error:
                detail, wait = str(error), 5 * (attempt + 1)
            if attempt < self.attempts - 1:
                time.sleep(wait)
        raise LLMError(f"Gave up after {self.attempts} attempts: {detail}")


    def _reply(self, choice: dict) -> str:
        """Message text, or the first tool call written as {"name": ..., "arguments": {...}}."""
        message = choice.get("message") or {}
        for call in message.get("tool_calls") or []:
            try:
                function = call["function"]
                return json.dumps({"name": function["name"], "arguments": json.loads(function["arguments"] or "{}")})
            except (KeyError, TypeError, ValueError):
                continue
        content = message.get("content") or ""
        if not content:
            self.last_rejection = f"empty reply, finish_reason={choice.get('finish_reason')}"
        return content


def _failed_generation(text: str) -> str:
    try:
        return str(json.loads(text)["error"].get("failed_generation") or "")
    except (ValueError, KeyError, TypeError, AttributeError):
        return ""


def client_from_env(environ=os.environ, tools: list | None = None) -> ChatClient | None:
    """LLM_API_KEY + LLM_BASE_URL + LLM_MODEL, or just GROQ_API_KEY / GEMINI_API_KEY."""
    if environ.get("LLM_API_KEY"):
        if not (environ.get("LLM_BASE_URL") and environ.get("LLM_MODEL")):
            raise LLMError("LLM_API_KEY also needs LLM_BASE_URL and LLM_MODEL")
        return ChatClient(environ["LLM_BASE_URL"], environ["LLM_API_KEY"], environ["LLM_MODEL"], tools=tools)
    for variable, (base_url, model) in PROVIDERS.items():
        if environ.get(variable):
            return ChatClient(base_url, environ[variable], environ.get("LLM_MODEL") or model, tools=tools)
    return None
