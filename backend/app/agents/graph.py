"""
Main LangGraph orchestrator (Planner-Only Architecture).

Flow:
START
  → intent_node
  → planning_node
  → tool_node
  → final_node
END

Key Principles:
- NO direct_answer shortcut
- ALL intents go through planning
- LLM itself is treated as a tool (direct_llm)
- RAG is handled via rag_subgraph
- Finance is handled via financial_education tool
"""

from typing import Literal
import logging

from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage

from app.agents.state import ChatState
from app.agents.nodes import (
    intent_node,
    planning_node,
    tool_node,
    final_node,
    observe_node,
)

# ───────────────────────────────────────────────
# LOGGING
# ───────────────────────────────────────────────

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ───────────────────────────────────────────────
# ROUTING LOGIC
# ───────────────────────────────────────────────

def route_after_intent(state: ChatState) -> Literal["planning"]:
    """
    Universal routing:
    Every intent goes to planning.

    Why:
    - Enables multi-step reasoning
    - Allows LLM/tool/RAG chaining
    - Avoids shortcut logic bugs
    """
    intent = state.get("intent")
    logger.info(f"[ROUTER] Intent classified as: {intent}")
    return "planning"

def route_after_tool(state: ChatState) -> Literal["tool", "final"]:
    """
    Decide whether to continue executing the plan or finish.
    """

    current_step = state.get("current_step", 0)
    plan = state.get("plan", [])

    if current_step < len(plan):
        return "tool"

    return "final"

def route_after_observe(state: ChatState) -> Literal["tool", "planning", "final"]:
    """
    Route based on observation decisions.
    
    This is the core of the agent loop:
    - Replan needed? → Go back to planning
    - Continue? → Execute next tool
    - Done? → Finalize response
    """
    
    if state.get("should_replan", False):
        logger.info("[ROUTER] Replanning triggered")
        return "planning"
    
    if state.get("should_continue", False):
        logger.info("[ROUTER] Continuing execution")
        return "tool"
    
    logger.info("[ROUTER] Execution complete, finalizing")
    return "final"


# ───────────────────────────────────────────────
# BUILD GRAPH
# ───────────────────────────────────────────────

def build_main_graph():
    graph = StateGraph(ChatState)

    # Nodes
    graph.add_node("intent", intent_node)
    graph.add_node("planning", planning_node)
    graph.add_node("tool", tool_node)
    graph.add_node("observe", observe_node)
    graph.add_node("final", final_node)

    # Entry
    graph.add_edge(START, "intent")

    # Intent → Planning (always)
    graph.add_conditional_edges(
        "intent",
        route_after_intent,
        {
            "planning": "planning",
        },
    )

    # Execution path
   # planning → first execution
    graph.add_edge("planning", "tool")

    # tool → observe
    graph.add_edge("tool", "observe")

    # observe → next decision
    graph.add_conditional_edges(
        "observe",
        route_after_observe,
        {
            "tool": "tool",         # continue execution
            "planning": "planning", # replan
            "final": "final",       # finish
        },
    )

    graph.add_edge("final", END)
    
    return graph.compile()

# Export compiled graph
chatbot_graph = build_main_graph()




# ───────────────────────────────────────────────
# OPTIONAL VISUALIZATION
# ───────────────────────────────────────────────

def visualize_graph(output_path: str = "agent_graph.png"):
    """
    Save a Mermaid PNG visualization of the graph.
    """
    try:
        png = chatbot_graph.get_graph().draw_mermaid_png()
        with open(output_path, "wb") as f:
            f.write(png)
        logger.info(f"📊 Graph visualization saved to {output_path}")
    except Exception as e:
        logger.warning(f"Could not visualize graph: {e}")

__all__ = ["chatbot_graph","visualize_graph"]

