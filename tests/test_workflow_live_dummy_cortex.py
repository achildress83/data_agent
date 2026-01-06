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

    def _pick_output(self, query: str) -> str:
        q = query.lower()
        default = self.outputs.get(self.call_idx, f"dummy result {self.call_idx}")

        if "alphacorp" in q:
            return self.outputs.get(2, default)
        if "betasystems" in q:
            return self.outputs.get(3, default)
        if "gammatech" in q:
            return self.outputs.get(4, default)

        wants_top = any(
            k in q
            for k in (
                "top 3",
                "top three",
                "most trades",
                "most traded",
                "trades last quarter",
            )
        )
        wants_funding = "funding" in q

        if wants_top and wants_funding:
            return " ".join(self.outputs[i] for i in sorted(self.outputs))

        if wants_top:
            return self.outputs.get(1, default)

        if wants_funding:
            funding_steps = [2, 3, 4]
            funding_bits = [self.outputs[i] for i in funding_steps if i in self.outputs]
            if funding_bits:
                return " ".join(funding_bits)

        return default

    def invoke(self, payload):
        # payload shape: {"messages": "<agent_query string>"}
        raw_query = payload.get("messages", "")
        query = " ".join(raw_query) if isinstance(raw_query, list) else str(raw_query)
        content = self._pick_output(query)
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

    planner_idx = 0
    executor_idx = 0
    for msg in result.get("messages", []):
        name = getattr(msg, "name", None)
        if name in ("initial_plan", "replan"):
            planner_idx += 1
            print(f"[planner] output {planner_idx}:", msg.content)
        elif name == "executor":
            executor_idx += 1
            print(f"[executor] output {executor_idx}:", msg.content)

    print("[workflow] final_answer:", result.get("final_answer"))

    assert result.get("final_answer")
