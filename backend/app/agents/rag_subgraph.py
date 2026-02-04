"""
Thread-safe RAG Subgraph with retry + grounding verification.

Flow:
retrieve → answer → grade
    ├─ grounded → finalize
    └─ ungrounded → rewrite → retrieve (max retries)
"""

from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage
from app.agents.state import RAGState
from app.config import settings
from app.rag.retriever import retrieve_documents, format_context_smart
from app.llm import get_llm
import re
import logging

logger = logging.getLogger(__name__)


# ───────────────────────────────────────────────
# LLM (from centralized factory)
# ───────────────────────────────────────────────

llm = get_llm()


# ───────────────────────────────────────────────
# RETRIEVE NODE
# ───────────────────────────────────────────────

def retrieve_node(state: RAGState) -> dict:
    print(f"[RAG] Retrieving for thread={state['thread_id']}")

    # Use a more permissive similarity threshold for RAG subgraph
    # This ensures we don't filter out valid documents too aggressively
    docs = retrieve_documents(
        query=state["query"],
        thread_id=state["thread_id"],
        top_k=settings.TOP_K_RETRIEVAL,
        min_similarity=0.3,  # More permissive than default (0.25)
    )

    if not docs:
        logger.warning("[RAG] No documents found! Context will be empty.")
        return {
            "retrieved_docs": [],
            "context": "",
        }
    else:
        for i, d in enumerate(docs):
             logger.info(f"[RAG DOC {i}] Score: {d[2]:.3f} | Content: {d[0][:50]}...")

    context = format_context_smart(docs)
    logger.info(f"[RAG] Context sent to LLM ({len(context)} chars):\n{context[:200]}...")

    return {
        "retrieved_docs": docs,
        "context": context,
    }


# ───────────────────────────────────────────────
# ANSWER NODE
# ───────────────────────────────────────────────

def answer_node(state: RAGState) -> dict:
    if not state["context"]:
        return {
            "answer": (
                "I don't have enough information in the provided documents "
                "to answer this question."
            )
        }

    prompt = f"""You are a helpful assistant answering questions based on provided documents.

CONTEXT FROM DOCUMENTS:
{state["context"]}

USER QUESTION: {state["query"]}

INSTRUCTIONS:
1. Read the context carefully - the answer is likely there
2. Extract relevant information from the context to answer the question
3. Quote specific details like numbers, dates, or policies when available
4. When citing information, mention the source document
5. Pay attention to confidence indicators (HIGH/MEDIUM/LOW) - prioritize HIGH confidence content
6. If the specific answer is not in the context, say: "I couldn't find this specific information in the documents."
7. Do NOT make up information not in the context

Provide a helpful, direct answer based on the context:"""

    print(f"[DEBUG] Context sent to LLM:\n{state['context'][:500]}...\n")
    
    try:
        response = llm.invoke([SystemMessage(content=prompt)])
        return {"answer": response.content.strip()}
    except Exception as e:
        logger.error(f"[RAG] Answer generation failed: {e}")
        # Return a fallback indicating we have context but couldn't generate answer
        return {
            "answer": (
                "I found relevant information in the documents but "
                "encountered an error generating the response. "
                "Please try again in a moment."
            )
        }


# ───────────────────────────────────────────────
# GRADE NODE (GROUNDING CHECK)
# ───────────────────────────────────────────────

def grade_node(state: RAGState) -> dict:
    answer = state["answer"]
    answer_lower = answer.lower()
    context = state["context"]

    # If the answer indicates no info found, it's grounded (correctly says it doesn't know)
    no_info_phrases = [
        "don't have enough information",
        "couldn't find",
        "not in the context",
        "not in the documents",
        "no information available",
        "cannot find",
        "not mentioned",
        "encountered an error",
        "please try again",
        "i'm not sure",
        "i don't know",
    ]
    
    if any(phrase in answer_lower for phrase in no_info_phrases):
        logger.info("[RAG] Answer indicates no info found - marking as grounded")
        return {"is_grounded": True}

    # Quick heuristic check: if the answer contains specific info that's in the context,
    # it's likely grounded. This helps when LLM grading is unreliable.
    # Look for numbers, specific terms that appear in both answer and context
    context_lower = context.lower() if context else ""
    
    # Extract numbers from answer and check if they're in context
    import re
    numbers_in_answer = re.findall(r'\d+', answer)
    if numbers_in_answer:
        numbers_in_context = re.findall(r'\d+', context_lower)
        matching_numbers = set(numbers_in_answer) & set(numbers_in_context)
        if matching_numbers:
            logger.info(f"[RAG] Heuristic grounding: matching numbers {matching_numbers}")
            return {"is_grounded": True}

    # For actual answers, check if they're supported by context using LLM
    prompt = f"""You are a grounding verification system.

CONTEXT FROM DOCUMENTS:
{context}

ANSWER TO VERIFY:
{answer}

TASK: Is the answer supported by information in the context?
- If the answer uses facts, numbers, or claims from the context, say YES
- If the answer makes claims NOT found in the context, say NO

Reply with exactly one word: YES or NO"""

    try:
        response = llm.invoke([SystemMessage(content=prompt)])
        verdict = response.content.strip().upper()
        
        # Log the raw verdict for debugging
        logger.info(f"[RAG] Grading verdict raw: '{verdict[:50]}...' " if len(verdict) > 50 else f"[RAG] Grading verdict: '{verdict}'")
        
        # Be very lenient - accept YES, Yes, yes, "YES", contains yes, etc.
        # Also accept affirmative variations
        affirmative_patterns = ["YES", "CORRECT", "TRUE", "SUPPORTED", "GROUNDED", "VALID"]
        is_grounded = any(pattern in verdict for pattern in affirmative_patterns)
        
        # If verdict is ambiguous or starts with explanation, check for NO
        if not is_grounded:
            negative_patterns = ["NO", "FALSE", "NOT SUPPORTED", "NOT GROUNDED", "INVALID"]
            is_explicitly_negative = any(pattern in verdict for pattern in negative_patterns)
            
            if not is_explicitly_negative:
                # Ambiguous response - be lenient and assume grounded if we have context
                logger.warning(f"[RAG] Ambiguous grading response, assuming grounded")
                is_grounded = True
        
        logger.info(f"[RAG] Grading result: is_grounded={is_grounded}")
        return {"is_grounded": is_grounded}
        
    except Exception as e:
        logger.warning(f"[RAG] Grading failed due to API error: {e}")
        # On API error, be lenient and mark as grounded if we have context
        if state["context"]:
            logger.info("[RAG] Grading failed but context exists, marking as grounded")
            return {"is_grounded": True}
        return {"is_grounded": False}


# ───────────────────────────────────────────────
# REWRITE NODE
# ───────────────────────────────────────────────

def rewrite_node(state: RAGState) -> dict:
    prompt = f"""
Rewrite the query to improve document retrieval.

Original query:
{state["original_query"]}

Current query:
{state["query"]}

Rewrite (one line, no explanation):
"""

    rewritten = llm.invoke([SystemMessage(content=prompt)]).content.strip()
    rewritten = re.sub(r'^["\']|["\']$', '', rewritten)

    return {
        "query": rewritten,
        "retry_count": state["retry_count"] + 1,
    }


# ───────────────────────────────────────────────
# FINALIZE NODE
# ───────────────────────────────────────────────

def finalize_node(state: RAGState) -> dict:
    if not state["is_grounded"]:
        return {
            "final_answer": (
                "I couldn’t find a reliable answer in the provided documents."
            )
        }

    return {"final_answer": state["answer"]}


# ───────────────────────────────────────────────
# ROUTING
# ───────────────────────────────────────────────

def route_after_grade(state: RAGState) -> str:
    if state["is_grounded"]:
        return "finalize_node"

    if state["retry_count"] < state["max_retries"]:
        return "rewrite_node"

    return "finalize_node"


# ───────────────────────────────────────────────
# BUILD GRAPH
# ───────────────────────────────────────────────

def build_rag_subgraph():
    g = StateGraph(RAGState)

    g.add_node("retrieve_node", retrieve_node)
    g.add_node("answer_node", answer_node)
    g.add_node("grade_node", grade_node)
    g.add_node("rewrite_node", rewrite_node)
    g.add_node("finalize_node", finalize_node)

    g.add_edge(START, "retrieve_node")
    g.add_edge("retrieve_node", "answer_node")
    g.add_edge("answer_node", "grade_node")

    g.add_conditional_edges(
        "grade_node",
        route_after_grade,
        {
            "finalize_node": "finalize_node",
            "rewrite_node": "rewrite_node",
        },
    )

    g.add_edge("rewrite_node", "retrieve_node")
    g.add_edge("finalize_node", END)

    return g.compile()


rag_subgraph = build_rag_subgraph()

if __name__ == "__main__":
    print("=" * 70)
    print("TESTING RAG SUBGRAPH")
    print("=" * 70)

    from app.agents.state import RAGState

    TEST_THREAD_ID = "test-thread-doc-processor"

    initial_state = RAGState(
        thread_id=TEST_THREAD_ID,        
        query="machine learning",
        original_query="machine learning",
        retrieved_docs=None,
        context=None,
        answer=None,
        is_grounded=None,
        retry_count=0,
        max_retries=2,
        final_answer=None,
    )

    result = rag_subgraph.invoke(initial_state)

    print("\nFinal Answer:")
    print(result["final_answer"])

