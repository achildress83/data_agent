import json
import os
import pathlib
import sys
from types import SimpleNamespace
from typing import Any, List

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from openai import OpenAI

from helper import State, planner_node
from prompts import HumanMessage
from sample_questions import USER_QUESTIONS

SAMPLE_KEY = "trades_and_news"
query = USER_QUESTIONS.get(SAMPLE_KEY)

class OpenAIWrapper:
    """Minimal adapter so planner_node can call OpenAI with .invoke([...])."""

    def __init__(self, model: str):
        self.client = OpenAI()
        self.model = model
        self.captured: List[Any] = []

    def invoke(self, messages, effort="low", verbosity="low"):
        self.captured = messages
        # planner_node sends a single HumanMessage with the prompt string
        content = messages[0].content if messages else ""
        resp = self.client.responses.create(
            model=self.model,
            input=content,
            reasoning={"effort": effort},
            text={"verbosity": verbosity},
        )
        # Prefer the convenience attribute if present
        if hasattr(resp, "output_text"):
            text_content = resp.output_text
        else:
            # Fallback: concatenate any textual content fragments
            output = getattr(resp, "output", []) or []
            fragments: List[str] = []
            for item in output:
                parts = getattr(item, "content", []) or []
                for part in parts:
                    text = getattr(part, "text", "")
                    if text:
                        fragments.append(text)
            text_content = "".join(fragments)
        return SimpleNamespace(content=text_content)


@pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"),
    reason="Requires OPENAI_API_KEY for live OpenAI call.",
)
def test_planner_node_live_openai(monkeypatch):
    """Integration-style test: call OpenAI to build a real plan."""
    model = os.environ.get("OPENAI_MODEL", "gpt-5.1")
    llm = OpenAIWrapper(model=model)
    monkeypatch.setattr("helper.reasoning_llm", llm)

    user_question = query
    state: State = {
        "messages": [HumanMessage(content=user_question)],
        "current_step": 1,
    }  # type: ignore[assignment]

    command = planner_node(state)

    print("--------------User query:----------------")
    print(user_question)
    print("--------------Planner plan:--------------")
    print(json.dumps(command.update["plan"], indent=2))

    assert command.goto == "executor"
    assert isinstance(command.update["plan"], dict)
    assert command.update["plan"], "Planner returned an empty plan"
    # basic shape: keys like "1", "2", etc.
    assert all(isinstance(k, str) for k in command.update["plan"].keys())
    # ensure we captured and sent the prompt to OpenAI
    assert llm.captured, "Planner did not send prompt to OpenAI"
    # ensure messages stored are HumanMessage
    assert isinstance(command.update["messages"][0], HumanMessage)
