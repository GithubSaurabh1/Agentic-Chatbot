"""
Agents module initialization.

Exports:
- Compiled chatbot graph
- Helper functions to run the agent (sync & async)
"""

from typing import Dict, Any, List, Optional
import logging

from langchain_core.messages import HumanMessage, AIMessage

from app.agents.graph import chatbot_graph, visualize_graph
from app.agents.state import ChatState, RAGState

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────
# ASYNC RUNNER
# ────────────────────────────────────────────────────────────────

async def run_chatbot(
    user_message: str,
    thread_id: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Run the chatbot graph asynchronously.

    Args:
        user_message: User input
        thread_id: REQUIRED (used for RAG document isolation)
        chat_history: Optional previous messages

    Returns:
        {
            response: str,
            intent: str,
            plan: list,
            thread_id: str
        }
    """
    try:
        messages = []

        if chat_history:
            for msg in chat_history:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))

        messages.append(HumanMessage(content=user_message))

        initial_state: ChatState = {
    # ── Messages ─────────────────────────────
    "messages": messages,

    # ── Intent & Query ───────────────────────
    "intent": None,
    "original_query": user_message,
    "current_query": user_message,

    # ── Planning ─────────────────────────────
    "plan": [],
    "current_step": 0,
    "tool_results": {},

    # ── Tool Selection (legacy-safe) ─────────
    "selected_tool": None,
    "tool_input": None,

    # ── RAG outputs ──────────────────────────
    "rag_context": None,
    "rag_answer": None,
    "rag_grounded": None,

    # ── Flow Control ─────────────────────────
    "retry_count": 0,
    "needs_context": False,

    # ── Final Output ─────────────────────────
    "final_response": None,

    # ── Identifiers ──────────────────────────
    "thread_id": conversation_id,
    # ── Loop Control ─────────────────────────
    "should_continue": True,
    "should_replan": False,
    "tool_metrics": [],
    "max_iterations": 10,
    "iteration_count": 0,
}


        logger.info(f"[AGENT] Async run | thread={thread_id} | query={user_message}")

        result = await chatbot_graph.ainvoke(initial_state)

        return {
            "response": result.get("final_response", ""),
            "intent": result.get("intent"),
            "plan": result.get("plan"),
            "thread_id": thread_id,
        }

    except Exception as e:
        logger.exception("❌ Async chatbot error")
        return {
            "response": "I encountered an internal error. Please try again.",
            "intent": "error",
            "thread_id": thread_id,
            "error": str(e),
        }


# ────────────────────────────────────────────────────────────────
# SYNC RUNNER (for CLI / tests)
# ────────────────────────────────────────────────────────────────

def run_chatbot_sync(
    user_message: str,
    thread_id: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Run the chatbot graph synchronously.
    """

    try:
        messages = []

        if chat_history:
            for msg in chat_history:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))

        messages.append(HumanMessage(content=user_message))

        initial_state: ChatState = {
            "messages": messages,
            "intent": None,
            "original_query": None,
            "current_query": None,
            "plan": None,
            "current_step": 0,
            "tool_results": {},
            "final_response": None,
            "thread_id": thread_id,

            "should_continue": True,
            "should_replan": False,
            "tool_metrics": [],
            "max_iterations": 10,
            "iteration_count": 0,
        }

        logger.info(f"[AGENT] Sync run | thread={thread_id} | query={user_message}")

        result = chatbot_graph.invoke(initial_state)

        return {
            "response": result.get("final_response", ""),
            "intent": result.get("intent"),
            "plan": result.get("plan"),
            "thread_id": thread_id,
        }

    except Exception as e:
        logger.exception("❌ Sync chatbot error")
        return {
            "response": "I encountered an internal error. Please try again.",
            "intent": "error",
            "thread_id": thread_id,
            "error": str(e),
        }


# ────────────────────────────────────────────────────────────────
# EXPORTS
# ────────────────────────────────────────────────────────────────

__all__ = [
    "chatbot_graph",
    "visualize_graph",
    "run_chatbot",
    "run_chatbot_sync",
    "ChatState",
    "RAGState",
]
