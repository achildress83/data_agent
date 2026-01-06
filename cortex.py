import json
import os
from typing import Any, Literal, Type

try:
    from snowflake.snowpark import Session
    from snowflake.core import Root
    from snowflake.core.cortex.lite_agent_service import AgentRunRequest
    SNOWFLAKE_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency for tests
    Session = Any  # type: ignore
    Root = Any  # type: ignore
    AgentRunRequest = Any  # type: ignore
    SNOWFLAKE_AVAILABLE = False

try:
    from telemetry import instrument, SpanAttributes  # type: ignore
except Exception:  # pragma: no cover - fallback no-op instrumentation
    def instrument(*args, **kwargs):  # type: ignore
        def deco(fn):
            return fn
        return deco

    class SpanAttributes:  # type: ignore
        class SpanType:
            RETRIEVAL = "RETRIEVAL"

        class RETRIEVAL:
            QUERY_TEXT = "query_text"
            RETRIEVED_CONTEXTS = "retrieved_contexts"

from pydantic import BaseModel, PrivateAttr

try:
    from langchain_openai import ChatOpenAI
    LANGCHAIN_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency for tests
    ChatOpenAI = None  # type: ignore
    LANGCHAIN_AVAILABLE = False

from langgraph.types import Command
from langgraph.prebuilt import create_react_agent
from prompts import State, HumanMessage, agent_system_prompt

# Create a Snowflake session if available; otherwise leave None for tests.
if SNOWFLAKE_AVAILABLE:
    snowflake_connection_parameters = {
        "account": os.getenv("SNOWFLAKE_ACCOUNT"),
        "user": os.getenv("SNOWFLAKE_USER"),
        "password": os.getenv("SNOWFLAKE_PAT"),
        "database": os.getenv("SNOWFLAKE_DATABASE"),
        "schema": os.getenv("SNOWFLAKE_SCHEMA"),
        "role": os.getenv("SNOWFLAKE_ROLE"),
        "warehouse": os.getenv("SNOWFLAKE_WAREHOUSE"),
    }

    snowpark_session = Session.builder.configs(
        snowflake_connection_parameters
    ).create()
else:  # pragma: no cover
    snowpark_session = None


# Set semantic model file for analyst Text2SQL
SEMANTIC_MODEL_FILE = "....yaml"

# ---- Agent Setup ----
class CortexAgentArgs(BaseModel):
    query: str

class CortexAgentTool:
    name: str = "CortexAgent"
    description: str = "answers questions using metrics"
    args_schema: Type[CortexAgentArgs] = CortexAgentArgs

    _session: Session = PrivateAttr()
    _root: Root = PrivateAttr()
    _agent_service: Any = PrivateAttr()

    def __init__(self, session: Session):
        self._session = session
        self._root = Root(session) if SNOWFLAKE_AVAILABLE else None
        self._agent_service = self._root.cortex_agent_service if self._root else None

    def _build_request(self, query: str) -> AgentRunRequest:
        """Construct a Text2SQL-only Cortex agent request for the given user query."""
        return AgentRunRequest.from_dict({
            "model": "gpt-5.1",
            "tools": [
                {"tool_spec": {"type": "cortex_analyst_text_to_sql", "name": "analyst1"}},
            ],
            "tool_resources": {
                "analyst1": {"semantic_model_file": SEMANTIC_MODEL_FILE}
            },
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": query}]}
            ]
        })

    def _consume_stream(self, stream):
        """Consume streaming Cortex events, stitching together text and the final SQL."""
        text, sql = "", ""
        for evt in stream.events():
            try:
                delta = (evt.data.get("delta") if isinstance(evt.data, dict)
                         else json.loads(evt.data).get("delta")
                         or json.loads(evt.data).get("data", {}).get("delta"))
            except Exception:
                continue

            if not isinstance(delta, dict):
                continue

            for item in delta.get("content", []):
                if item.get("type") == "text":
                    text += item.get("text", "")
                elif item.get("type") == "tool_results":
                    for result in item["tool_results"].get("content", []):
                        if result.get("type") != "json":
                            continue
                        j = result["json"]
                        text += j.get("text", "")
                        sql = j.get("sql", sql)
        return text, sql

    def run(self, query: str, **kwargs):
        """
        Retrieve data from Snowflake using Text2SQL.
        """
        req = self._build_request(query)
        stream = self._agent_service.run(req) if self._agent_service else None
        text, sql = self._consume_stream(stream) if stream else ("", "")

        results_str = ""
        if sql:
            try:
                # Ensure warehouse is set explicitly before running the SQL
                self._session.sql("USE WAREHOUSE SALES_INTELLIGENCE_WH").collect()

                df = self._session.sql(sql.rstrip(";")).to_pandas()
                results_str = df.to_string(index=False)
            except Exception as e:
                results_str = f"SQL execution error: {e}"

        return text, sql, results_str

cortex_agent_tool = CortexAgentTool(session=snowpark_session) if SNOWFLAKE_AVAILABLE else None

if SNOWFLAKE_AVAILABLE and LANGCHAIN_AVAILABLE:
    llm = ChatOpenAI(model="gpt-4o")
    cortex_agent = create_react_agent(llm, tools=[cortex_agent_tool.run], prompt=agent_system_prompt(f"""
            You are the Researcher. You can answer questions 
            using issuer data.
            Do not take any further action.
        """))
else:  # pragma: no cover
    cortex_agent = None

@instrument(
    span_type=SpanAttributes.SpanType.RETRIEVAL,
    attributes=lambda ret, exception, *args, **kwargs: {
        SpanAttributes.RETRIEVAL.QUERY_TEXT: args[0].get("agent_query") if args[0].get("agent_query") else None,
        SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS: [
            ret.update["messages"][-1].content
        ] if hasattr(ret, "update") else "No tool call",
    },
)
def cortex_agents_research_node(
    state: State,
) -> Command[Literal["executor"]]:
    query = state.get("agent_query", state.get("user_query", ""))
    # Call the tool with the string query
    if cortex_agent is None:  # pragma: no cover - should be monkeypatched in tests
        raise RuntimeError("cortex_agent is not configured (Snowflake unavailable).")
    agent_response = cortex_agent.invoke({"messages":query})
    # Compose a message content string with all results new HumanMessage with the result
    new_message = HumanMessage(content=agent_response['messages'][-1].content, name="cortex_researcher")
    # Append to the message history
    goto = "executor"
    return Command(
        update={"messages": [new_message]},
        goto=goto,
    )
