"""
State definitions for the LangGraph chatbot.

Defines TWO states:
1. ChatState – main graph (intent → planning → tools → final)
2. RAGState  – document retrieval subgraph (retrieve → answer → grade → retry)
"""

from typing import TypedDict, Annotated, Optional, List, Dict, Any
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from app.agents.cancellation import CancellationToken


# ═══════════════════════════════════════════════════════════════════
# MAIN GRAPH STATE
# ═══════════════════════════════════════════════════════════════════

class ChatState(TypedDict):
    """
    Main LangGraph state flowing through the entire chatbot.
    """

    # ───────────────────────────────────────────────────────────────
    # CORE IDENTIFIERS
    # ───────────────────────────────────────────────────────────────

    thread_id: str

    # ───────────────────────────────────────────────────────────────
    # CHAT HISTORY
    # ───────────────────────────────────────────────────────────────

    messages: Annotated[List[BaseMessage], add_messages]

    # ───────────────────────────────────────────────────────────────
    # INTENT & ROUTING
    # ───────────────────────────────────────────────────────────────

    intent: Optional[str]
    needs_context: bool
   

    # ───────────────────────────────────────────────────────────────
    # QUERY TRACKING
    # ───────────────────────────────────────────────────────────────

    original_query: Optional[str]
    current_query: Optional[str]

    # ───────────────────────────────────────────────────────────────
    # PLANNING (CRITICAL)
    # ───────────────────────────────────────────────────────────────

    plan: List[Dict[str, Any]]
    """
    Ordered execution plan.
    """

    current_step: int
    """
    Index of the currently executing plan step.
    """

    tool_results: Dict[int, Any]
    """
    Outputs of executed tools keyed by step index.
    """

    # ───────────────────────────────────────────────────────────────
    # RAG RESULTS
    # ───────────────────────────────────────────────────────────────

    rag_context: Optional[str]
    rag_answer: Optional[str]
    rag_grounded: Optional[bool]

    retry_count: int

    # ───────────────────────────────────────────────────────────────
    # AGENTIC CONTROL
    # ───────────────────────────────────────────────────────────────

    should_continue: bool
    should_replan: bool
    tool_metrics: list[Dict[str, Any]]
    max_iterations: int
    iteration_count: int
    
    # ───────────────────────────────────────────────────────────────
    # FINAL OUTPUT
    # ───────────────────────────────────────────────────────────────
    cancel_token: CancellationToken
    final_response: Optional[str]


# ═══════════════════════════════════════════════════════════════════
# RAG SUBGRAPH STATE
# ═══════════════════════════════════════════════════════════════════

class RAGState(TypedDict):
    """
    State used ONLY inside the RAG subgraph.
    """

    thread_id: str

    query: str
    original_query: str

    retrieved_docs: Optional[List[Any]]
    context: Optional[str]

    answer: Optional[str]
    is_grounded: Optional[bool]

    retry_count: int
    max_retries: int

    final_answer: Optional[str]


# ═══════════════════════════════════════════════════════════════════
# QUICK SELF-TEST
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from langchain_core.messages import HumanMessage

    chat_state = ChatState(
        thread_id="test-thread",
        messages=[HumanMessage(content="Explain transformers")],
        intent=None,
        needs_context=False,
        original_query=None,
        current_query=None,
        plan=[],
        current_step=0,
        tool_results={},
        rag_context=None,
        rag_answer=None,
        rag_grounded=None,
        retry_count=0,
        final_response=None,
    )

    print("✓ ChatState OK")

    rag_state = RAGState(
        thread_id="test-thread",
        query="What is machine learning?",
        original_query="What is machine learning?",
        retrieved_docs=None,
        context=None,
        answer=None,
        is_grounded=None,
        retry_count=0,
        max_retries=2,
        final_answer=None,
    )

    print("✓ RAGState OK")
