from time import perf_counter
from typing import Any, Dict


def record_tool_metric(
    *,
    tool: str,
    start_time: float,
    success: bool,
    error: str | None = None,
    args: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    duration_ms = round((perf_counter() - start_time) * 1000, 2)

    return {
        "tool": tool,
        "duration_ms": duration_ms,
        "success": success,
        "error": error,
        "args": args or {},
    }
