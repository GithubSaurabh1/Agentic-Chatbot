"""
Date and time tool.

Provides current date, time, day of week, and calendar information.

Features:
- Current date and time
- Day of week
- Week number
- Day of year
- Formatted for readability
"""

from langchain_core.tools import tool
from datetime import datetime


@tool
def get_datetime(input: str = "") -> str:
    """
    Get the current date, time, day of week, and timezone information.
    
    Returns detailed time information including:
    - Full date (Month DD, YYYY)
    - Day of week
    - Current time (12-hour format)
    - Week number of the year
    - Day number of the year
    
    Args:
        input: Not used (tool doesn't need input, but LangChain requires it)
    
    Returns:
        Formatted date and time information with emoji icons
    
    Example:
        get_datetime.invoke({})
        # Returns: 
        # 📅 **Current Date & Time**
        # 
        # 📆 **Date:** January 09, 2026 (Friday)
        # 🕐 **Time:** 02:30:45 PM
        # 📊 **Week:** Week 2 of 2026
        # 🔢 **Day of Year:** 9
    """
    # Get current datetime
    now = datetime.now()
    
    # Format the response with emojis and clear sections
    response = f"""📅 **Current Date & Time**

📆 **Date:** {now.strftime('%B %d, %Y')} ({now.strftime('%A')})
🕐 **Time:** {now.strftime('%I:%M:%S %p')}
📊 **Week:** Week {now.strftime('%W')} of {now.year}
🔢 **Day of Year:** {now.strftime('%j')}"""
    
    return response


# ═══════════════════════════════════════════════════════════════════
# TESTING
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Test the datetime tool:
    python backend/app/tools/datetime_tool.py
    """
    
    print("=" * 70)
    print("TESTING DATETIME TOOL")
    print("=" * 70)
    
    print("\n📝 Getting current date and time...")
    print("-" * 70)
    
    try:
        result = get_datetime.invoke({})
        print(result)
    except Exception as e:
        print(f"❌ Error: {e}")
    
    print("\n" + "=" * 70)
    
    # Show Python datetime format details
    print("\n💡 Date Format Details:")
    now = datetime.now()
    print(f"  Full format: {now.strftime('%A, %B %d, %Y at %I:%M:%S %p')}")
    print(f"  Short format: {now.strftime('%m/%d/%Y %H:%M')}")
    print(f"  ISO format: {now.isoformat()}")
    
    print("\n📊 Calendar Info:")
    print(f"  Year: {now.year}")
    print(f"  Month: {now.month} ({now.strftime('%B')})")
    print(f"  Day: {now.day}")
    print(f"  Weekday: {now.strftime('%A')}")
    print(f"  Week of year: {now.strftime('%W')}")
    print(f"  Day of year: {now.strftime('%j')}")
    
    print("\n" + "=" * 70)
    print("✓ Datetime tool test complete!")
    print("=" * 70)