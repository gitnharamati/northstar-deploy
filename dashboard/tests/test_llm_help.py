"""Readable LLM errors and baseline-generator choice. Run from repo root: python -m pytest dashboard/tests -q"""
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_help import FriendlyGenerator, GeneratorFailed, explain  # noqa: E402
from ui_logic import Dashboard  # noqa: E402


class FakeClaude:
    name, model, base = "anthropic:qwen2.5:7b-instruct", "qwen2.5:7b-instruct", "https://api.anthropic.com"

    def __init__(self, exc):
        self.exc = exc

    def generate(self, system, user):
        raise self.exc


def http_error(code, etype, message):
    body = json.dumps({"type": "error", "error": {"type": etype, "message": message}}).encode()
    return urllib.error.HTTPError("https://api.anthropic.com/v1/messages", code, "Bad Request", {}, io.BytesIO(body))


def test_bad_model_400_names_the_shared_variable():
    msg = explain(http_error(400, "invalid_request_error", "model: qwen2.5:7b-instruct"), FakeClaude(None))
    assert "RAG_LLM_MODEL" in msg and "qwen2.5:7b-instruct" in msg and "RAG_GENERATOR" in msg


def test_credit_400_explains_billing():
    msg = explain(http_error(400, "invalid_request_error", "Your credit balance is too low"), FakeClaude(None))
    assert "no credit" in msg and "credit balance is too low" in msg


def test_unreachable_ollama_suggests_starting_it():
    gen = FakeClaude(None)
    gen.base = "http://localhost:11434/v1"
    assert "ollama serve" in explain(urllib.error.URLError("refused"), gen)


def test_wrapper_raises_friendly_error():
    with pytest.raises(GeneratorFailed, match="ANTHROPIC_API_KEY was rejected"):
        FriendlyGenerator(FakeClaude(http_error(401, "authentication_error", "invalid x-api-key"))).generate("s", "u")


def test_api_key_alone_does_not_switch_baseline_to_claude(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.delenv("RAG_GENERATOR", raising=False)
    dash = Dashboard("none", runtime_dir=tmp_path)
    assert dash.baseline_name == "extractive" and "ignored" in dash.mode_banner()


def test_failed_baseline_shows_card_and_protected_still_answers(monkeypatch, tmp_path):
    monkeypatch.delenv("RAG_GENERATOR", raising=False)
    dash = Dashboard("none", runtime_dir=tmp_path)
    dash.baseline.generator = FriendlyGenerator(
        FakeClaude(http_error(400, "invalid_request_error", "model: qwen2.5:7b-instruct")))
    status, base, prot, *_ = dash.ask("Is multi-factor authentication required for remote corporate VPN access?")
    assert "No baseline answer" in base and "RAG_LLM_MODEL" in base
    assert "Answered from trusted documents" in status and "Citations:" in prot


def test_claude_request_omits_temperature(monkeypatch):
    import llm_help
    from rag import generator as rag_gen
    sent = {}
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setattr(rag_gen, "_post_json", lambda url, payload, headers: sent.update(payload) or
                        {"content": [{"type": "text", "text": "ok [D001]"}]})
    gen = llm_help.claude_generator()
    assert gen.generate("sys", "user") == "ok [D001]"
    assert "temperature" not in sent and sent["model"] == gen.model


def test_temperature_400_is_explained():
    msg = explain(http_error(400, "invalid_request_error", "`temperature` is deprecated for this model."),
                  FakeClaude(None))
    assert "temperature" in msg and "RAG_LLM_MODEL" not in msg


def test_workspace_error_and_header(monkeypatch):
    import llm_help
    from rag import generator as rag_gen
    msg = explain(http_error(401, "authentication_error", "This API key is not scoped to a workspace, so this "
                             "request must include the anthropic-workspace-id header"), FakeClaude(None))
    assert "ANTHROPIC_WORKSPACE_ID" in msg and "copied without spaces" not in msg
    sent = {}
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", "wrkspc_123")
    monkeypatch.setattr(rag_gen, "_post_json", lambda url, payload, headers: sent.update(headers) or
                        {"content": [{"type": "text", "text": "ok"}]})
    llm_help.claude_generator().generate("s", "u")
    assert sent["anthropic-workspace-id"] == "wrkspc_123"
