import json
import os
import pathlib
import sys
from typing import Any, Dict, List

import pytest
from openai import OpenAI

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from helper import State, executor_node  # noqa: E402
from prompts import HumanMessage  # noqa: E402
from sample_questions import SAMPLE_PLANS, USER_QUESTIONS  # noqa: E402

SAMPLE_KEY = "trades_and_funding"
query = USER_QUESTIONS.get(SAMPLE_KEY)
plan = SAMPLE_PLANS.get(SAMPLE_KEY)

class DummyLLM:
    """Minimal stub to return a fixed executor JSON payload."""

    def __init__(self, payload: Dict[str, Any]):
        self.payload = payload
        self.seen = None

    def invoke(self, messages, *_, **__):
        self.seen = messages
        return type("Reply", (), {"content": json.dumps(self.payload)})


class OpenAIWrapper:
    """Adapter so executor_node can call OpenAI with .invoke([...])."""

    def __init__(self, model: str):
        self.client = OpenAI()
        self.model = model
        self.captured: List[Any] = []

    def invoke(self, messages, effort="low", verbosity="low"):
        self.captured = messages
        content = messages[0].content if messages else ""
        resp = self.client.responses.create(
            model=self.model,
            input=content,
            reasoning={"effort": effort},
            text={"verbosity": verbosity},
        )
        if hasattr(resp, "output_text"):
            text_content = resp.output_text
        else:
            output = getattr(resp, "output", []) or []
            fragments: List[str] = []
            for item in output:
                parts = getattr(item, "content", []) or []
                for part in parts:
                    text = getattr(part, "text", "")
                    if text:
                        fragments.append(text)
            text_content = "".join(fragments)
        return type("Reply", (), {"content": text_content})


def test_executor_happy_path(monkeypatch):
    payload = {
        "replan": False,
        "goto": "news_researcher",
        "reason": "Proceed with planned agent.",
        "query": "Find the top 3 traded companies.",
    }
    dummy_llm = DummyLLM(payload)
    monkeypatch.setattr("helper.reasoning_llm", dummy_llm)

    state: State = {
        "messages": [HumanMessage(content="start")],
        "plan": {"1": {"agent": "news_researcher", "action": "do something"}},
        "current_step": 1,
        "replan_attempts": {},
    }  # type: ignore[assignment]

    cmd = executor_node(state)

    assert cmd.goto == "news_researcher"
    assert cmd.update["current_step"] == 2  # advanced because goto matches planned agent
    assert cmd.update["replan_flag"] is False
    assert isinstance(cmd.update["messages"][0], HumanMessage)
    assert dummy_llm.seen is not None


@pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"),
    reason="Requires OPENAI_API_KEY for live OpenAI call.",
)
def test_executor_live_openai(monkeypatch):
    """Integration-style executor call against OpenAI."""
    model = os.environ.get("OPENAI_MODEL", "gpt-5.1")
    llm = OpenAIWrapper(model=model)
    monkeypatch.setattr("helper.reasoning_llm", llm)

    # Provide a simple plan for step 1.
    state: State = {
        "messages": [HumanMessage(content=query)],
        "plan": plan
        or {"1": {"agent": "cortex_researcher", "action": "Fetch trades and funding info"}},
        "current_step": 1,
        "replan_attempts": {},
    }  # type: ignore[assignment]

    cmd = executor_node(state)

    print("Executor response (goto/query):")
    print(json.dumps({"goto": cmd.goto, "query": cmd.update.get("agent_query")}, indent=2))

    assert isinstance(cmd.update["messages"][0], HumanMessage)
    assert cmd.goto in ["planner", "news_researcher", "cortex_researcher", "chart_generator", "chart_summarizer", "synthesizer"]
