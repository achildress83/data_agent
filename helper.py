import json
import os
from types import SimpleNamespace
from typing import Any, Dict, List, Literal, Optional

# from langgraph.graph import MessagesState
from langgraph.types import Command
from openai import OpenAI

from prompts import (
    MAX_REPLANS,
    HumanMessage,
    State,
    executor_prompt,
    plan_prompt,
)


class ReasoningLLM:
    """Adapter to expose `.invoke([...])` via OpenAI responses (gpt-5.1)."""

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-5.1")
        self.client = OpenAI()

    def invoke(self, messages, effort: str = "low", verbosity: str = "low"):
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
        return SimpleNamespace(content=text_content)


reasoning_llm = ReasoningLLM()

def planner_node(state: State) \
        -> Command[Literal['executor']]:
    """
    Runs the planning LLM and stores the resulting plan in state.
    """
    # 1. Invoke LLM with the planner prompt
    llm_reply = reasoning_llm.invoke([plan_prompt(state)])

    # 2. Validate JSON
    try:
        content_str = llm_reply.content if isinstance(llm_reply.content, str) else str(llm_reply.content)
        parsed_plan = json.loads(content_str)
    except json.JSONDecodeError:
        raise ValueError(f"Planner returned invalid JSON:\n{llm_reply.content}")

    # 3. Store as current plan only
    replan         = state.get("replan_flag", False)
    updated_plan: Dict[str, Any] = parsed_plan

    return Command(
        update={
            "plan":         updated_plan,
            "messages":     [HumanMessage(
                                content=llm_reply.content,
                                name="replan" if replan else "initial_plan"
                             )],
            "user_query":   state.get("user_query",
                                      state["messages"][0].content),
           "current_step": 1 if not replan else state["current_step"],
           # Preserve replan flag so executor runs planned agent once before reconsidering
           "replan_flag":  state.get("replan_flag", False),
           "last_reason":  "",
           "enabled_agents": state.get("enabled_agents"),
        },
        goto="executor",
    )


# ## Create executor
# ────────────────────────────────────────────────────────────────────────
def executor_node(
    state: State,
) -> Command[Literal["web_researcher", "cortex_researcher", "chart_generator", "synthesizer", "planner"]]:

    plan: Dict[str, Any] = state.get("plan", {})
    step: int = state.get("current_step", 1)

    # 0) If we *just* replanned, run the planned agent once before reconsidering.
    if state.get("replan_flag"):
        planned_agent = plan.get(str(step), {}).get("agent")
        return Command(
            update={
                "replan_flag": False,
                "current_step": step + 1,  # advance because we executed the planned agent
            },
            goto=planned_agent,
        )

    # 1) Build prompt & call LLM
    llm_reply = reasoning_llm.invoke([executor_prompt(state)])
    try:
        content_str = llm_reply.content if isinstance(llm_reply.content, str) else str(llm_reply.content)
        parsed = json.loads(content_str)
        replan: bool = parsed["replan"]
        goto: str   = parsed["goto"]
        reason: str = parsed["reason"]
        query: str  = parsed["query"]
    except Exception as exc:
        raise ValueError(f"Invalid executor JSON:\n{llm_reply.content}") from exc

    # Update the state
    updates: Dict[str, Any] = {
        "messages": [HumanMessage(content=llm_reply.content, name="executor")],
        "last_reason": reason,
        "agent_query": query,
    }

    # Replan accounting
    replans: Dict[int, int] = state.get("replan_attempts", {}) or {}
    step_replans = replans.get(step, 0)

    # 2) Replan decision
    if replan:
        if step_replans < MAX_REPLANS:
            replans[step] = step_replans + 1
            updates.update({
                "replan_attempts": replans,
                "replan_flag": True,     # ensure next turn executes the planned agent once
                "current_step": step,    # stay on same step for the new plan
            })
            return Command(update=updates, goto="planner")
        else:
            # Cap hit: skip this step; let next step (or synthesizer) handle termination
            next_agent = plan.get(str(step + 1), {}).get("agent", "synthesizer")
            updates["current_step"] = step + 1
            return Command(update=updates, goto=next_agent)

    # 3) Happy path: run chosen agent; advance only if following the plan
    planned_agent = plan.get(str(step), {}).get("agent")
    updates["current_step"] = step + 1 if goto == planned_agent else step
    updates["replan_flag"] = False
    return Command(update=updates, goto=goto)


# ## Create Synthesizer
# ────────────────────────────────────────────────────────────────────────
def synthesizer_node(state: State) -> Command[Literal[END]]:
    """
    Creates a concise, human‑readable summary of the entire interaction,
    **purely in prose**.

    It ignores structured tables or chart IDs and instead rewrites the
    relevant agent messages (research results, chart commentary, etc.)
    into a short final answer.
    """
    # Gather informative messages for final synthesis
    relevant_msgs = [
        m.content for m in state.get("messages", [])
        if getattr(m, "name", None) in ("web_researcher", "cortex_researcher", "chart_generator", "chart_summarizer")
    ]

    user_question = state.get("user_query", state.get("messages", [{}])[0].content if state.get("messages") else "")

    synthesis_instructions = (
            "You are the Synthesizer. Use the context below to directly answer the user's question. " 
            "Perform any lightweight calculations, comparisons, or inferences required. " 
            "Do not invent facts not supported by the context. If data is missing, say what's missing and, if helpful, " 
            "offer a clearly labeled best-effort estimate with assumptions.\n\n" 
            "Produce a concise response that fully answers the question, with the following guidance:\n" 
            "- Start with the direct answer (one short paragraph or a tight bullet list).\n"
            "- Include key figures from any 'Results:' tables (e.g., totals, top items).\n"
            "- If any message contains citations, include them as a brief 'Citations: [...]' line.\n"
            "- Keep the output crisp; avoid meta commentary or tool instructions."
        )

    summary_prompt = [
        HumanMessage(content=(
            f"User question: {user_question}\n\n"
            f"{synthesis_instructions}\n\n"
            f"Context:\n\n" + "\n\n---\n\n".join(relevant_msgs)
        ))
    ]
    llm_reply = llm.invoke(summary_prompt)

    reply_content = llm_reply.content
    if isinstance(reply_content, list):
        reply_text = "".join([c if isinstance(c, str) else str(c) for c in reply_content])
    else:
        reply_text = str(reply_content)
    answer = reply_text.strip()
    print(f"Synthesizer answer: {answer}")

    return Command(
        update={
            "final_answer": answer,
            "messages": [HumanMessage(content=answer, name="synthesizer")],
        },
        goto=END,           # hand off to the END node
    )
