try:
    from langchain.schema import HumanMessage
except ImportError:
    from langchain_core.messages import HumanMessage
from workflow import build_graph

query = "What are our top 3 customer deals? Chart the deal value for each."
print(f"Query: {query}")
state = {
            "messages": [HumanMessage(content=query)],
            "user_query": query,
            "enabled_agents": ["cortex_researcher", "web_researcher", "chart_generator", "chart_summarizer", "synthesizer"],
        }
graph = build_graph()
graph.invoke(state)

print("--------------------------------")