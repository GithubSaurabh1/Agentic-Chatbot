from langchain.callbacks.base import BaseCallbackHandler
from app.agents.events import AgentEvent


class StreamingCallbackHandler(BaseCallbackHandler):
    """
    Captures token-level streaming from LLMs
    and converts them into AgentEvents.
    """

    def __init__(self, event_buffer: list[AgentEvent]):
        self.event_buffer = event_buffer

    def on_llm_new_token(self, token: str, **kwargs):
        self.event_buffer.append({
            "type": "partial",
            "tool": "llm",
            "content": token,
        })
