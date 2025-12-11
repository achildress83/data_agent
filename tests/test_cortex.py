import json
import pathlib
import sys
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cortex  # noqa: E402
from cortex import CortexAgentTool, cortex_agents_research_node  # noqa: E402
from prompts import HumanMessage, State  # noqa: E402


class DummyStream:
    def __init__(self, events):
        self._events = events

    def events(self):
        return self._events


class DummyService:
    def __init__(self, stream):
        self.stream = stream

    def run(self, _req):
        return self.stream


class DummySession:
    def __init__(self):
        self.executed = []
        self.query = None

    def sql(self, query: str):
        self.executed.append(query)
        self.query = query
        return self

    def collect(self):
        return None

    def to_pandas(self):
        class DummyDF:
            def to_string(self, index=False):
                return "rows"

        return DummyDF()


class DummyRoot:
    def __init__(self, session):
        self.cortex_agent_service = None


def test_build_request_and_run(monkeypatch):
    # Prepare a fake stream with text and SQL coming from the tool
    delta = {
        "content": [
            {"type": "text", "text": "partial answer "},
            {
                "type": "tool_results",
                "tool_results": {
                    "content": [
                        {
                            "type": "json",
                            "json": {"text": "more text", "sql": "SELECT 1"},
                        }
                    ]
                },
            },
        ]
    }
    events = [SimpleNamespace(data={"delta": delta})]
    stream = DummyStream(events)

    dummy_service = DummyService(stream)
    dummy_session = DummySession()

    monkeypatch.setattr(cortex, "Root", lambda session: SimpleNamespace(cortex_agent_service=dummy_service))

    tool = CortexAgentTool(session=dummy_session)

    req = tool._build_request("test query")
    assert req.model == "gpt-5.1"
    assert req.tools[0]["tool_spec"]["type"] == "cortex_analyst_text_to_sql"

    text, sql, results = tool.run("test query")
    print("Request model/tools:", req.model, req.tools)
    print("Streamed text:", text)
    print("Streamed sql:", sql)
    print("Results string:", results)
    print("Executed SQL statements:", dummy_session.executed)
    assert "partial answer" in text and "more text" in text
    assert sql == "SELECT 1"
    assert results == "rows"
    # Ensure warehouse and query were executed
    assert any("USE WAREHOUSE" in q for q in dummy_session.executed)
    assert dummy_session.query.rstrip(";") == "SELECT 1"


def test_research_node(monkeypatch):
    dummy_agent = SimpleNamespace(
        invoke=lambda payload: {"messages": [SimpleNamespace(content="answer text")]}
    )
    monkeypatch.setattr(cortex, "cortex_agent", dummy_agent)

    state: State = {
        "agent_query": "find stuff",
        "messages": [HumanMessage(content="hi")],
    }  # type: ignore[assignment]

    cmd = cortex_agents_research_node(state)  # type: ignore[arg-type]

    print("Research node update:", cmd.update)
    print("Goto:", cmd.goto)
    assert cmd.goto == "executor"
    assert isinstance(cmd.update["messages"][0], HumanMessage)
    assert cmd.update["messages"][0].content == "answer text"
