"""Chat clients with tool calling for the agent planner and writer.

Two backends, both plain urllib (no SDK) so the app still runs offline when no LLM is present:

* ``ChatClient`` - any OpenAI-compatible endpoint (Ollama, LM Studio, vLLM, OpenAI).
      OPENAI_BASE_URL  default http://localhost:11434/v1   (Ollama)
      RAG_LLM_MODEL    default qwen2.5:7b-instruct
      OPENAI_API_KEY   optional (not needed for Ollama)

* ``ClaudeChatClient`` - the Anthropic Messages API (Claude). Opt-in only: ``AGENT_LLM=anthropic``.
      ANTHROPIC_API_KEY       required
      RAG_LLM_MODEL           optional; must be a Claude model (default claude-sonnet-5-5)
      ANTHROPIC_BASE_URL      optional (default https://api.anthropic.com)
      ANTHROPIC_WORKSPACE_ID  optional (keys not scoped to one workspace need it)

``AGENT_LLM`` picks the backend:
    none / offline   no LLM: deterministic planner, extractive answers
    auto (default)   Ollama / OpenAI-compatible if reachable, else offline. Never Claude: a paid API is
                     used only when asked for by name, not because its key happens to be set.
    ollama / openai  OpenAI-compatible client without the reachability probe
    anthropic        Claude (also accepts "claude")
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

DEFAULT_CLAUDE_MODEL = "claude-sonnet-5-5"

# Why make_llm() returned no client, for the dashboard banner ("" when an LLM is connected or
# the user chose offline mode on purpose).
LAST_NOTE = ""


class LLMError(RuntimeError):
    pass


def _http_error_text(exc: urllib.error.HTTPError) -> str:
    """'HTTP 401: invalid x-api-key' from an Anthropic/OpenAI JSON error body, else the bare status."""
    try:
        body = json.loads(exc.read().decode() or "{}")
        err = body.get("error", body)
        msg = err.get("message") if isinstance(err, dict) else str(err)
    except Exception:
        msg = ""
    return f"HTTP {exc.code}: {msg or exc.reason}"


class ChatClient:
    def __init__(self, base_url: str | None = None, model: str | None = None,
                 api_key: str | None = None, timeout: int = 90, temperature: float = 0.0):
        self.base = (base_url or os.environ.get("OPENAI_BASE_URL") or "http://localhost:11434/v1").rstrip("/")
        self.model = model or os.environ.get("RAG_LLM_MODEL") or "qwen2.5:7b-instruct"
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.timeout, self.temperature = timeout, temperature
        self.name = f"openai-compatible:{self.model}"

    def _post(self, path: str, payload: dict) -> dict:
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base + path, data=json.dumps(payload).encode(), headers=headers,
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode())
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

    def available(self) -> bool:
        try:
            req = urllib.request.Request(self.base + "/models", method="GET")
            with urllib.request.urlopen(req, timeout=3) as r:
                return r.status == 200
        except Exception:
            return False

    def chat(self, messages: list[dict], tools: list[dict] | None = None, max_tokens: int = 600) -> dict:
        """Returns the assistant message dict: {'content': str|None, 'tool_calls': [...]|None}."""
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature,
                   "max_tokens": max_tokens}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        data = self._post("/chat/completions", payload)
        try:
            return data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected LLM response: {str(data)[:200]}") from exc

    def generate(self, system: str, user: str) -> str:
        """Plain completion, same signature as northstar_rag generators."""
        msg = self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])
        return (msg.get("content") or "").strip()


class ClaudeChatClient:
    """Claude (Anthropic Messages API) behind the same interface as ``ChatClient``.

    The agent speaks OpenAI-style messages and tool calls; this class translates them to the
    Messages API and translates Claude's reply back, so ``agent.py`` needs no Claude-specific code.
    No sampling parameters are sent: current Claude models reject a non-default temperature.
    """

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: int = 90):
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise LLMError("AGENT_LLM=anthropic needs ANTHROPIC_API_KEY. Create a key at "
                           "platform.claude.com (Settings > API keys) and set it as an environment variable.")
        self.model = model or os.environ.get("RAG_LLM_MODEL") or DEFAULT_CLAUDE_MODEL
        if not self.model.lower().startswith("claude"):
            raise LLMError(f"RAG_LLM_MODEL={self.model} is not a Claude model, but AGENT_LLM=anthropic. "
                           f"Unset RAG_LLM_MODEL (default {DEFAULT_CLAUDE_MODEL}) or set it to a Claude model.")
        self.base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        self.timeout = timeout
        self.name = f"anthropic:{self.model}"

    # ---------------------------------------------------------------- translation
    @staticmethod
    def _to_claude_tools(tools: list[dict]) -> list[dict]:
        out = []
        for t in tools:
            fn = t.get("function", t)
            out.append({"name": fn["name"], "description": fn.get("description", ""),
                        "input_schema": fn.get("parameters") or {"type": "object", "properties": {}}})
        return out

    @staticmethod
    def _to_claude_messages(messages: list[dict]) -> tuple[str, list[dict]]:
        """OpenAI-style messages -> (system prompt, Messages API messages)."""
        system, out = [], []

        def add(role: str, blocks: list[dict]) -> None:
            if not blocks:
                return
            if out and out[-1]["role"] == role:        # the API wants user/assistant turns to alternate
                out[-1]["content"].extend(blocks)
            else:
                out.append({"role": role, "content": blocks})

        for m in messages:
            role, content = m.get("role"), m.get("content") or ""
            if role == "system":
                system.append(content)
            elif role == "user":
                add("user", [{"type": "text", "text": content}] if content else [])
            elif role == "assistant":
                blocks = [{"type": "text", "text": content}] if content else []
                for c in m.get("tool_calls") or []:
                    fn = c.get("function", {})
                    raw = fn.get("arguments") or {}
                    try:
                        args = json.loads(raw) if isinstance(raw, str) else dict(raw)
                    except json.JSONDecodeError:
                        args = {}
                    blocks.append({"type": "tool_use", "id": c.get("id") or fn.get("name", "call"),
                                   "name": fn.get("name", ""), "input": args})
                add("assistant", blocks)
            elif role == "tool":
                add("user", [{"type": "tool_result", "tool_use_id": m.get("tool_call_id") or m.get("name", ""),
                              "content": content}])
        return "\n\n".join(system), out

    @staticmethod
    def _from_claude(data: dict) -> dict:
        """Messages API reply -> OpenAI-style assistant message."""
        text, calls = [], []
        for b in data.get("content") or []:
            if b.get("type") == "text":
                text.append(b.get("text", ""))
            elif b.get("type") == "tool_use":
                calls.append({"id": b.get("id"), "type": "function",
                              "function": {"name": b.get("name", ""), "arguments": json.dumps(b.get("input") or {})}})
        return {"content": "".join(text) or None, "tool_calls": calls or None}

    # ---------------------------------------------------------------- API
    def _post(self, payload: dict) -> dict:
        headers = {"content-type": "application/json", "x-api-key": self.api_key,
                   "anthropic-version": "2023-06-01"}
        if os.environ.get("ANTHROPIC_WORKSPACE_ID"):
            headers["anthropic-workspace-id"] = os.environ["ANTHROPIC_WORKSPACE_ID"]
        req = urllib.request.Request(self.base + "/v1/messages", data=json.dumps(payload).encode(),
                                     headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as exc:
            raise LLMError(f"Claude request failed: {_http_error_text(exc)}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise LLMError(f"Claude request failed: {exc}") from exc

    def chat(self, messages: list[dict], tools: list[dict] | None = None, max_tokens: int = 600) -> dict:
        system, msgs = self._to_claude_messages(messages)
        payload = {"model": self.model, "max_tokens": max_tokens, "messages": msgs}
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = self._to_claude_tools(tools)
            payload["tool_choice"] = {"type": "auto"}
        data = self._post(payload)
        if "content" not in data:
            raise LLMError(f"Unexpected Claude response: {str(data)[:200]}")
        return self._from_claude(data)

    def generate(self, system: str, user: str) -> str:
        msg = self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])
        return (msg.get("content") or "").strip()


def make_llm(mode: str | None = None):
    """Build the agent's LLM client from AGENT_LLM (see the module docstring), or None for offline mode.

    When no client is returned, ``LAST_NOTE`` says why, so the dashboard can show the reason.
    """
    global LAST_NOTE
    LAST_NOTE = ""
    mode = (mode or os.environ.get("AGENT_LLM", "auto")).strip().lower()
    if mode in ("none", "offline", "off"):
        return None
    if mode in ("anthropic", "claude"):
        try:
            return ClaudeChatClient()
        except LLMError as exc:
            LAST_NOTE = str(exc)
            return None
    client = ChatClient()
    if mode == "auto" and not client.available():
        LAST_NOTE = f"no Ollama / OpenAI-compatible server reachable at {client.base}"
        return None
    return client
