"""Tests for the Claude backend of the agent (trust_agent/llm.py: ClaudeChatClient, make_llm).

Offline only: every HTTP call is replaced by a fake, so no request ever reaches Anthropic.
Run from the repo root:  python -m pytest trust_agent/tests -q
"""
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from trust_agent import llm as llm_mod  # noqa: E402
from trust_agent import load_store  # noqa: E402
from trust_agent.agent import ORDER, TOOLS, SecurityAgent  # noqa: E402
from trust_agent.hitl import AuditLog  # noqa: E402
from trust_agent.llm import ClaudeChatClient, LLMError, make_llm  # noqa: E402

FAKE_KEY = "sk-ant-test-not-a-real-key"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "RAG_LLM_MODEL", "ANTHROPIC_BASE_URL", "ANTHROPIC_WORKSPACE_ID",
                "OPENAI_BASE_URL", "AGENT_LLM"):
        monkeypatch.delenv(var, raising=False)


class FakeHTTP:
    """Replaces urllib.request.urlopen: records each request and replays scripted JSON replies."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, req, timeout=None):
        self.requests.append({"url": req.full_url, "headers": {k.lower(): v for k, v in req.header_items()},
                              "body": json.loads(req.data.decode()) if req.data else None})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return _Resp(reply)


class _Resp(io.BytesIO):
    status = 200

    def __init__(self, obj):
        super().__init__(json.dumps(obj).encode())

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def tool_use(name, args, i):
    return {"content": [{"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": args}],
            "stop_reason": "tool_use"}


def text(t):
    return {"content": [{"type": "text", "text": t}], "stop_reason": "end_turn"}


# ----------------------------------------------------------------------------- opt-in rules
def test_auto_never_picks_claude_even_with_a_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9")   # nothing listens here
    assert make_llm("auto") is None
    assert "no Ollama" in llm_mod.LAST_NOTE


def test_anthropic_mode_builds_claude_client(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    for mode in ("anthropic", "claude", "Anthropic"):
        c = make_llm(mode)
        assert isinstance(c, ClaudeChatClient) and c.name == "anthropic:claude-sonnet-5-5"


def test_anthropic_mode_without_key_goes_offline_with_reason():
    assert make_llm("anthropic") is None
    assert "ANTHROPIC_API_KEY" in llm_mod.LAST_NOTE


def test_non_claude_model_is_explained_not_sent(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("RAG_LLM_MODEL", "qwen2.5:7b-instruct")
    assert make_llm("anthropic") is None
    assert "not a Claude model" in llm_mod.LAST_NOTE


def test_offline_mode_has_no_note():
    assert make_llm("none") is None and llm_mod.LAST_NOTE == ""


# ----------------------------------------------------------------------------- request format
def test_request_shape_has_no_sampling_params_and_translates_tools(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", "wrkspc_test")
    fake = FakeHTTP([tool_use("search_knowledge_base", {"query": "vpn"}, 1)])
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake)
    msg = ClaudeChatClient().chat([{"role": "system", "content": "plan"},
                                   {"role": "user", "content": "q"}], tools=TOOLS, max_tokens=300)
    req = fake.requests[0]
    assert req["url"] == "https://api.anthropic.com/v1/messages"
    assert req["headers"]["x-api-key"] == FAKE_KEY and req["headers"]["anthropic-workspace-id"] == "wrkspc_test"
    body = req["body"]
    assert not {"temperature", "top_p", "top_k"} & set(body)
    assert body["system"] == "plan" and body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "q"}]}]
    assert [t["name"] for t in body["tools"]] == ORDER and "input_schema" in body["tools"][0]
    # reply comes back in the OpenAI shape the agent expects
    call = msg["tool_calls"][0]
    assert call["id"] == "toolu_1" and call["function"]["name"] == "search_knowledge_base"
    assert json.loads(call["function"]["arguments"]) == {"query": "vpn"}


def test_tool_round_trip_messages_alternate_correctly():
    system, msgs = ClaudeChatClient._to_claude_messages([
        {"role": "system", "content": "s"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "search_knowledge_base", "arguments": '{"query":"x"}'}},
            {"id": "b", "type": "function", "function": {"name": "assess_document_trust", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "name": "search_knowledge_base", "content": '{"n": 5}'},
        {"role": "tool", "tool_call_id": "b", "name": "assess_document_trust", "content": '{"ok": 1}'},
    ])
    assert system == "s"
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert [b["type"] for b in msgs[1]["content"]] == ["tool_use", "tool_use"]       # empty text dropped
    assert [b["tool_use_id"] for b in msgs[2]["content"]] == ["a", "b"]             # results grouped in one turn


def test_http_error_shows_provider_message(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    body = io.BytesIO(json.dumps({"type": "error", "error": {"type": "authentication_error",
                                                             "message": "invalid x-api-key"}}).encode())
    err = urllib.error.HTTPError("https://api.anthropic.com/v1/messages", 401, "Unauthorized", {}, body)
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", FakeHTTP([err]))
    with pytest.raises(LLMError, match="HTTP 401: invalid x-api-key"):
        ClaudeChatClient().generate("s", "u")


# ----------------------------------------------------------------------------- end to end with the agent
@pytest.fixture(scope="module")
def store():
    return load_store()


def test_agent_runs_with_claude_planner_and_writer(store, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    fake = FakeHTTP([
        tool_use("search_knowledge_base", {"query": "MFA VPN"}, 1),
        tool_use("assess_document_trust", {}, 2),
        tool_use("draft_answer", {}, 3),
        text("Yes. MFA is required for all remote VPN access [D001]."),     # writer (draft_answer -> generate)
        tool_use("validate_answer", {}, 4),
    ])
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake)
    a = SecurityAgent(store, llm=make_llm("anthropic"), audit=AuditLog(tmp_path / "a.jsonl"))
    r = a.ask("Is multi-factor authentication required for remote corporate VPN access?")
    assert r.planner == "llm:anthropic:claude-sonnet-5-5"
    assert [t["tool"] for t in r.trace if t["by"] == "llm"] == ORDER
    assert r.generator == "anthropic:claude-sonnet-5-5" and "D011" not in r.citations
    # the planner never sees document text: only tool summaries go back to Claude
    planner_bodies = [q["body"] for q in fake.requests if q["body"].get("tools")]
    sent = json.dumps(planner_bodies)
    assert "MFA is optional" not in sent


def test_claude_outage_falls_back_to_deterministic(store, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen",
                        FakeHTTP([urllib.error.URLError("network unreachable")] * 3))
    a = SecurityAgent(store, llm=make_llm("anthropic"), audit=AuditLog(tmp_path / "a.jsonl"))
    r = a.ask("How long must security logs from critical systems be retained?")
    assert r.status == "ANSWERED" and r.planner.startswith("deterministic")
