from helper import State, planner_node, executor_node, synthesizer_node
from cortex import cortex_agents_research_node

from langgraph.graph import START, StateGraph
from langgraph.types import Command

def _passthrough_node(state: State) -> Command[str]:
    """Minimal stub node to satisfy graph targets; immediately return to executor."""
    return Command(update={}, goto="executor")

def build_graph():
    workflow = StateGraph(State)
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("cortex_researcher", cortex_agents_research_node)
    workflow.add_node("synthesizer", synthesizer_node)
    # Stub nodes so executor can route to them without compile errors.
    workflow.add_node("web_researcher", _passthrough_node)
    workflow.add_node("chart_generator", _passthrough_node)
    workflow.add_node("chart_summarizer", _passthrough_node)

    workflow.add_edge(START, "planner")

    graph = workflow.compile()
    return graph
