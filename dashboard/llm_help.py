"""Plain-language help for LLM backend problems (App Lead component).

The RAG Lead's generators (``northstar_rag/rag/generator.py``) raise raw ``urllib`` errors such as
``HTTP Error 400: Bad Request`` and drop the API's explanation. This module wraps a generator so
the dashboard can tell the user what went wrong and which setting to change, without editing that
read-only module.
"""
from __future__ import annotations

import json
import os
import socket
import urllib.error

ON_WINDOWS = os.name == "nt"


def env_cmd(var: str, value: str | None) -> str:
    """Shell command that sets (or clears, when value is None) an environment variable."""
    if ON_WINDOWS:
        return f'$env:{var}="{value}"' if value is not None else f"Remove-Item Env:{var}"
    return f"export {var}={value}" if value is not None else f"unset {var}"


OFFLINE_FIX = (f"Quick fix that needs no account: run  {env_cmd('RAG_GENERATOR', 'extractive')}  "
               "and restart the dashboard (offline answers, no LLM).")


def claude_generator():
    """The RAG Lead's AnthropicGenerator, minus the ``temperature`` field.

    Current Claude models (Sonnet 5.x, Opus 4.7+) reject any non-default temperature with HTTP 400,
    and ``northstar_rag/rag/generator.py`` always sends ``temperature: 0``. This subclass sends the
    same request without it. Imported lazily so this module works without the RAG package on the path.
    """
    from rag.generator import AnthropicGenerator, _post_json

    class ClaudeGenerator(AnthropicGenerator):
        def generate(self, system: str, user: str) -> str:
            headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
            if os.environ.get("ANTHROPIC_WORKSPACE_ID"):  # keys not scoped to a workspace need this
                headers["anthropic-workspace-id"] = os.environ["ANTHROPIC_WORKSPACE_ID"]
            data = _post_json(f"{self.base}/v1/messages", {
                "model": self.model, "max_tokens": self.max_tokens, "system": system,
                "messages": [{"role": "user", "content": user}],
            }, headers)
            return "".join(b.get("text", "") for b in data.get("content", [])
                           if b.get("type") == "text").strip()

    return ClaudeGenerator()


class GeneratorFailed(RuntimeError):
    """Raised by FriendlyGenerator; ``str(exc)`` is a message meant for the end user."""


def _backend(gen) -> str:
    name = getattr(gen, "name", "") or type(gen).__name__
    return name.split(":", 1)[0].lower()


def _api_message(exc: urllib.error.HTTPError) -> tuple[str, str]:
    """(error type, message) from an Anthropic- or OpenAI-style JSON error body."""
    try:
        raw = exc.read().decode("utf-8", "replace")
    except Exception:
        return "", ""
    try:
        err = json.loads(raw).get("error", {})
        if isinstance(err, dict):
            return str(err.get("type", "")), str(err.get("message", ""))
        return "", str(err)
    except (ValueError, AttributeError):
        return "", raw.strip()[:300]


def explain(exc: BaseException, gen) -> str:
    """Turn a generator exception into a short, actionable message."""
    backend = _backend(gen)
    model = getattr(gen, "model", "?")
    base = getattr(gen, "base", "")
    key_var = "ANTHROPIC_API_KEY" if backend == "anthropic" else "OPENAI_API_KEY"
    who = "the Anthropic (Claude) API" if backend == "anthropic" else f"the LLM server at {base or '?'}"
    origin = ("ANTHROPIC_API_KEY is set, so Claude was chosen" if backend == "anthropic"
              and os.environ.get("RAG_GENERATOR", "auto").lower() == "auto" else f"RAG_GENERATOR={backend}")

    if isinstance(exc, urllib.error.HTTPError):
        etype, msg = _api_message(exc)
        low = f"{etype} {msg}".lower()
        detail = f" The server said: \"{msg}\"" if msg else ""
        if "temperature" in low or "top_p" in low or "top_k" in low:
            hint = (f"The model \"{model}\" doesn't accept the temperature setting the RAG code sends. "
                    "The dashboard omits it for Claude; if you see this from the command line, "
                    "northstar_rag/rag/generator.py needs the same change.")
        elif "workspace" in low:
            hint = ("This API key isn't scoped to a workspace, so each request must name one. Either create a key "
                    "inside a workspace in the Claude Console, or set "
                    f"{env_cmd('ANTHROPIC_WORKSPACE_ID', 'wrkspc_...')} to the workspace's ID.")
        elif "credit balance" in low or "billing" in low or "quota" in low:
            hint = (f"The account behind {key_var} has no credit or billing set up. Add credit in the "
                    "provider's console, or use another backend.")
        elif exc.code in (401, 403) or "authentication" in low or "api key" in low or "permission" in low:
            hint = f"{key_var} was rejected. Check that the key is current and copied without spaces."
        elif exc.code == 404 or "model" in low:
            hint = (f"The model \"{model}\" isn't available on {who}. RAG_LLM_MODEL is shared by every "
                    "backend, so a value meant for Ollama (e.g. qwen2.5:7b-instruct) breaks Claude and vice "
                    f"versa. Fix: {env_cmd('RAG_LLM_MODEL', None)}  or set it to a model this backend offers.")
        elif exc.code == 429 or "rate" in low:
            hint = "Rate limit reached. Wait a minute and ask again."
        elif exc.code >= 500 or "overloaded" in low:
            hint = f"{who} is having problems (HTTP {exc.code}). Try again shortly."
        else:
            hint = f"{who} refused the request (HTTP {exc.code})."
        return f"Baseline LLM call failed ({origin}). {hint}{detail}\n{OFFLINE_FIX}"

    if isinstance(exc, (TimeoutError, socket.timeout)):
        return (f"Baseline LLM call timed out waiting for {who}. A local model may still be loading; "
                f"try again.\n{OFFLINE_FIX}")
    if isinstance(exc, urllib.error.URLError):
        extra = ("Is Ollama running? Start it with  ollama serve  (or open the Ollama app)."
                 if "11434" in base else "Check the address and your internet connection.")
        return f"Couldn't reach {who} ({exc.reason}). {extra}\n{OFFLINE_FIX}"
    if isinstance(exc, RuntimeError) and "API_KEY is not set" in str(exc):
        return f"{exc}. Set the key, or choose another backend.\n{OFFLINE_FIX}"
    return f"Baseline LLM call failed: {type(exc).__name__}: {exc}\n{OFFLINE_FIX}"


class FriendlyGenerator:
    """Wraps any generator; failures become GeneratorFailed with a readable message."""

    def __init__(self, gen):
        self._gen = gen
        self.name = getattr(gen, "name", type(gen).__name__)

    def __getattr__(self, item):  # set_context, model, base ... pass through
        return getattr(self._gen, item)

    @property
    def inner(self):
        return self._gen

    def generate(self, system: str, user: str) -> str:
        try:
            return self._gen.generate(system, user)
        except Exception as exc:  # noqa: BLE001 - every failure gets a readable message
            raise GeneratorFailed(explain(exc, self._gen)) from exc
