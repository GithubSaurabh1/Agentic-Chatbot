"""
Tools module - Registry of all available tools.

This file collects all tools in one place so other modules
can easily import them.

Usage:
    from app.tools import TOOLS_REGISTRY, TOOLS_LIST
    
    # Get specific tool
    tool = TOOLS_REGISTRY["web_search"]
    
    # Get all tools as a list
    all_tools = TOOLS_LIST
"""

from app.tools.web_search import web_search
from app.tools.weather import get_weather
from app.tools.calculator import calculator
from app.tools.datetime_tool import get_datetime
from app.tools.finance import financial_education


# ═══════════════════════════════════════════════════════════════════
# TOOLS REGISTRY
# ═══════════════════════════════════════════════════════════════════

TOOLS_REGISTRY = {
    "web_search": web_search,
    "get_weather": get_weather,
    "calculator": calculator,
    "get_datetime": get_datetime,
    "financial_education": financial_education  # RENAMED from finance_advisor
}
"""
Dictionary of all available tools.

Key: Tool name (string)
Value: Tool function (callable)

Tools:
- web_search: Search the web using SearxNG
- get_weather: Real-time weather data
- calculator: Math operations and percentages
- get_datetime: Current date and time
- financial_education: LLM-powered financial advice (RENAMED!)

Why we need this:
- Easy lookup: TOOLS_REGISTRY["web_search"]
- Dynamic tool selection in planning_node
- Clean and organized

Example:
    tool_name = "get_weather"
    tool_fn = TOOLS_REGISTRY[tool_name]
    result = tool_fn.invoke({"input": "London"})
"""

# ═══════════════════════════════════════════════════════════════════
# TOOLS LIST
# ═══════════════════════════════════════════════════════════════════

TOOLS_LIST = list(TOOLS_REGISTRY.values())
"""
List of all tool functions.

Used by:
- LangChain agents (if we ever need them)
- Tool introspection
- Testing all tools at once

Example:
    for tool in TOOLS_LIST:
        print(tool.name)
"""

# ═══════════════════════════════════════════════════════════════════
# EXPORTS
# ═══════════════════════════════════════════════════════════════════

__all__ = [
    # Registry
    "TOOLS_REGISTRY",
    "TOOLS_LIST",
    
    # Individual tools (for direct import)
    "web_search",
    "get_weather",
    "calculator",
    "get_datetime",
    "financial_education"  # RENAMED
]


# ═══════════════════════════════════════════════════════════════════
# TESTING
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Test the tools registry:
    python backend/app/tools/__init__.py
    """
    
    print("=" * 60)
    print("TOOLS REGISTRY")
    print("=" * 60)
    
    print(f"\nTotal tools: {len(TOOLS_REGISTRY)}")
    
    print("\nAvailable tools:")
    for i, (name, tool) in enumerate(TOOLS_REGISTRY.items(), 1):
        print(f"  {i}. {name}")
        print(f"     Function: {tool.name}")
        desc = tool.description[:80] + "..." if len(tool.description) > 80 else tool.description
        print(f"     Description: {desc}")
        print()
    
    print("=" * 60)
    print("✓ All tools loaded successfully!")
    print("=" * 60)
    
    print("\n💡 Changes:")
    print("  - finance_advisor → financial_education")
    print("  - Focus: Education & advice (not stock quotes)")
    print("  - LLM-powered personalized guidance")