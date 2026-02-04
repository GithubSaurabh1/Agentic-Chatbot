from typing import TypedDict, Literal, Optional


class AgentEvent(TypedDict):
    type: Literal[
        "thinking",
        "tool_start",
        "tool_end",
        "partial",
        "final",
        "error",
    ]
    content: str
    tool: Optional[str]
