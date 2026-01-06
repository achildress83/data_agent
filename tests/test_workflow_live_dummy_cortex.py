import os
import pathlib
import sys
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cortex  # noqa: E402
from prompts import HumanMessage  # noqa: E402
from sample_questions import SAMPLE_CORTEX_OUTPUT, USER_QUESTIONS  # noqa: E402
from workflow import build_graph  # noqa: E402


class DummyCortexAgent:
    """Returns deterministic messages instead of calling Snowflake Cortex."""

    def __init__(self, outputs):
        self.outputs = outputs
        self.call_idx = 1

    def invoke(self, payload):
        # payload shape: {"messages": "<agent_query string>"}
        content = self.outputs.get(self.call_idx, f"dummy result {self.call_idx}")
        print(f"[dummy cortex] step {self.call_idx}: {content}")
        self.call_idx += 1
        return {"messages": [SimpleNamespace(content=content)]}


@pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"),
    reason="Requires OPENAI_API_KEY for live planner/executor/synthesizer.",
)
def test_full_graph_live_except_cortex(monkeypatch):
    monkeypatch.setattr(
        cortex,
        "cortex_agent",
        DummyCortexAgent(SAMPLE_CORTEX_OUTPUT["trades_and_funding"]),
    )

    user_query = USER_QUESTIONS["trades_and_funding"]
    state = {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "current_step": 1,
        # Constrain choices to keep the live call predictable.
        "enabled_agents": ["cortex_researcher", "synthesizer"],
    }

    graph = build_graph()
    result = graph.invoke(state)

    print("[workflow] final_answer:", result.get("final_answer"))

    assert result.get("final_answer")
