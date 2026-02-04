from langchain_core.messages import HumanMessage, AIMessage
from app.agents.graph import chatbot_graph
from app.agents.state import ChatState
from app.agents.events import AgentEvent
from app.agents.streaming import StreamingCallbackHandler
from app.agents.cancellation import CancellationToken
from app.llm import get_llm


async def stream_chatbot(
    *,
    user_message: str,
    thread_id: str,
    chat_history: list[dict],
):
    """
    Generator that yields AgentEvents incrementally.
    """

    events: list[AgentEvent] = []

    messages = [
        HumanMessage(content=m["content"]) if m["role"] == "user"
        else AIMessage(content=m["content"])
        for m in chat_history
    ]
    messages.append(HumanMessage(content=user_message))

    llm = get_llm(streaming=True)
    handler = StreamingCallbackHandler(events)
    cancel_token = CancellationToken()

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
        "events": events,
        "llm": llm,
        "callbacks": [handler],
        "cancel_token": cancel_token,
    }

    # 🔁 Stream graph execution
    try:
        async for update in chatbot_graph.astream(state):
            if cancel_token.is_cancelled():
                events.append({
                    "type": "error",
                    "tool": None,
                    "content": "⛔ Generation cancelled by client",
                })
                break

            while events:
                yield events.pop(0)

    finally:
        cancel_token.cancel()
