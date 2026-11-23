"""Project-wide pytest setup: tests run offline and never call a paid or local LLM.

Without this, tests that build a RAGPipeline with generator=None pick the backend from the
environment ("auto"), so an ANTHROPIC_API_KEY on the developer's machine turns a unit test into
a real Claude call that can fail with HTTP 400/401 or cost money.

To deliberately test against a live LLM, set NORTHSTAR_LIVE_LLM=1 before running pytest.
"""
import os

if os.environ.get("NORTHSTAR_LIVE_LLM") != "1":
    os.environ["RAG_GENERATOR"] = "extractive"  # baseline answers: offline, deterministic
    os.environ["AGENT_LLM"] = "none"             # agent planner: no Ollama / OpenAI probe
