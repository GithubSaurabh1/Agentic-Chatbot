from langchain_core.messages import HumanMessage, AIMessage
from app.agents.graph import chatbot_graph
from app.agents.state import ChatState

async def run_chatbot(
    *,
    user_message: str,
    thread_id: str,
    chat_history: list[dict],
) -> dict:

    messages = [
        HumanMessage(content=m["content"]) if m["role"] == "user"
        else AIMessage(content=m["content"])
        for m in chat_history
    ]

    messages.append(HumanMessage(content=user_message))

    state: ChatState = {
        "thread_id": thread_id,
        "messages": messages,
        "intent": None,
        "needs_context": False,
        "original_query": None,
        "current_query": None,
        "plan": [],
        "current_step": 0,
        "tool_results": {},
        "tool_metrics": [],
        "should_continue": True,
        "should_replan": False,
        "final_response": None,
    }

    result = await chatbot_graph.ainvoke(state)

    return {
        "final_response": result["final_response"],
        "intent": result.get("intent"),
        "plan": result.get("plan", []),
        "tool_metrics": result.get("tool_metrics", []),
    }
