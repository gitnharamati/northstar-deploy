"""Minimal OpenAI-compatible chat client with tool calling (Ollama, LM Studio, vLLM, OpenAI).

    OPENAI_BASE_URL  default http://localhost:11434/v1   (Ollama)
    RAG_LLM_MODEL    default qwen2.5:7b-instruct
    OPENAI_API_KEY   optional (not needed for Ollama)

No SDK dependency: plain urllib so the app runs offline when no LLM is present.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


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


def make_llm(mode: str | None = None):
    """mode: 'none' -> None (offline); 'auto' -> ChatClient if reachable else None; 'ollama' -> ChatClient."""
    mode = (mode or os.environ.get("AGENT_LLM", "auto")).lower()
    if mode in ("none", "offline", "off"):
        return None
    client = ChatClient()
    if mode == "auto" and not client.available():
        return None
    return client
