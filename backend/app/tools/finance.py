"""
Financial Education & Advice Tool (RENAMED & REFOCUSED).

This tool provides:
1. LLM-generated financial advice and guidance
2. Educational content about personal finance
3. Investment strategies and tips
4. Budgeting and saving advice
5. Retirement planning guidance

Focus: Education and personalized advice (NOT real-time stock quotes)
For stock prices, users should visit financial websites/apps.
"""

from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage,HumanMessage
import sys
import os

# Add backend directory to sys.path to allow running this file directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from app.config import settings
from app.llm import get_llm

FINANCIAL_LLM = get_llm()

@tool
def financial_education(input: str) -> str:
    """
    Get personalized financial advice, education, and guidance.
    
    This tool provides:
    - Investment strategies and tips
    - Saving and budgeting advice
    - Retirement planning guidance
    - Debt management strategies
    - Financial goal setting
    - Personal finance education
    
    Covers both US and Indian markets.
    
    Args:
        input: Your financial question or topic
    
    Returns:
        Personalized, educational financial guidance
    
    Examples:
        "How should I start investing with 50,000 rupees?"
        "Best retirement plans in India?"
        "How to create a monthly budget?"
        "Should I pay off debt or invest?"
        "Explain mutual funds vs stocks"
        "Tax saving tips under Section 80C"
    
    Note: For real-time stock prices, please visit:
    - Yahoo Finance, Google Finance (US stocks)
    - MoneyControl, NSE/BSE websites (Indian stocks)
    """
    try:
        query = input.strip()
        
        # Initialize LLM
        
        # Enhanced system prompt for financial education
        system_prompt = """You are an expert financial educator and advisor.

Your mission:
- Educate people about personal finance in clear, simple terms
- Provide actionable, practical advice
- Consider both US and Indian financial contexts when relevant
- Break down complex concepts into easy-to-understand explanations
- Empower users to make informed financial decisions

Topics you cover:
📊 **Investing:**
- Stocks, bonds, mutual funds, index funds, ETFs
- Risk management and diversification
- Long-term vs short-term investing
- SIP (Systematic Investment Plan) for Indian users
- 401(k), IRA for US users
- PPF, EPF, NPS for Indian users

💰 **Saving & Budgeting:**
- 50/30/20 rule
- Emergency fund building
- High-yield savings accounts
- Fixed deposits (India)
- Money management techniques

🏦 **Retirement Planning:**
- How much to save
- Retirement account types
- Tax-advantaged accounts
- Pension plans

💳 **Debt Management:**
- Avalanche vs Snowball methods
- Credit card debt strategies
- Loan consolidation
- Good debt vs bad debt

📈 **Financial Goals:**
- Setting SMART financial goals
- Creating action plans
- Tracking progress
- Adjusting strategies

Style guidelines:
- Use simple, jargon-free language
- Provide specific examples and scenarios
- Include step-by-step action plans
- Use bullet points for clarity
- Add relevant numbers and calculations when helpful
- Be encouraging and supportive
- Acknowledge different life situations

IMPORTANT:
- Focus on education, not predictions
- Don't guarantee returns or outcomes
- Explain risks honestly
- Encourage research and due diligence
- Suggest professional consultation for complex situations
- Never provide specific stock recommendations
- For stock prices, direct users to financial websites"""

        user_message = f"""User Question: {query}

Provide comprehensive, educational financial guidance. Include:
1. Direct answer to their question
2. Key concepts explained simply
3. Actionable steps they can take
4. Relevant examples
5. Important considerations or warnings

Keep response focused and practical (4-6 paragraphs)."""

        # Generate personalized advice
        print(f"[FINANCIAL EDUCATION] Generating advice for: {query[:60]}...")
        
        response = FINANCIAL_LLM.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message)
        ])
        
        advice = response.content.strip()
        
        # Add helpful disclaimer and resources
        advice += """

---

⚠️ **Disclaimer:** This is general educational information only, not personalized financial advice. Please consult a licensed financial advisor for decisions specific to your situation.

📚 **Additional Resources:**
- For Indian markets: MoneyControl, ET Money, Groww
- For US markets: Investopedia, The Motley Fool, Bogleheads
- For stock prices: Yahoo Finance, Google Finance, NSE/BSE"""
        
        return advice
    
    except Exception as e:
        print(f"[FINANCIAL EDUCATION ERROR] {e}")
        import traceback
        traceback.print_exc()
        
        # Fallback with basic guidance
        return f"""I apologize for the technical difficulty. Let me provide some general guidance on "{query}":

**General Financial Principles:**

📊 **For Investing:**
- Start with understanding your goals and risk tolerance
- Diversification is key - don't put all eggs in one basket
- Consider low-cost index funds for beginners
- Time in market > timing the market
- Research thoroughly before investing

💰 **For Saving/Budgeting:**
- Build an emergency fund (3-6 months of expenses)
- Follow the 50/30/20 rule: 50% needs, 30% wants, 20% savings
- Automate your savings
- Track spending to identify areas to cut

🏦 **Indian-Specific:**
- PPF, EPF for tax-free retirement savings
- Mutual funds via SIP for disciplined investing
- Section 80C for tax savings (up to ₹1.5 lakh)
- NPS for additional retirement corpus

🇺🇸 **US-Specific:**
- 401(k) with employer match (free money!)
- Roth IRA for tax-free growth
- Low-cost index funds (VOO, VTI)
- HSA for healthcare savings

⚠️ **Disclaimer:** This is general educational information. Consult a licensed financial advisor for personalized advice.

Feel free to ask more specific questions about any of these topics!"""


# ═══════════════════════════════════════════════════════════════════
# TESTING
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Test the financial education tool:
    python backend/app/tools/finance.py
    """
    
    print("=" * 70)
    print("TESTING FINANCIAL EDUCATION & ADVICE TOOL")
    print("=" * 70)
    
    print(f"\n🤖 LLM Model: {settings.MODEL_NAME}")
    print(f"🎯 Focus: Education & Personalized Advice (NOT stock quotes)")
    
    # Test cases - real financial questions
    test_cases = [
        "How should I start investing with ₹50,000?",
        "Explain the difference between mutual funds and stocks",
        "Best retirement planning strategy for someone in their 30s in India",
        "Should I pay off my credit card debt or start investing?",
        "How to create an emergency fund?"
    ]
    
    for i, query in enumerate(test_cases, 1):
        print(f"\n{'='*70}")
        print(f"TEST {i}: {query}")
        print('='*70)
        
        try:
            result = financial_education.invoke({"input": query})
            # Print first 600 chars
            if len(result) > 600:
                print(result[:600] + "\n\n... (truncated for display)")
            else:
                print(result)
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
        
        print()
    
    print("=" * 70)
    print("✓ Financial Education tool test complete!")
    print("=" * 70)
    
    print("\n💡 Tool Features:")
    print("✅ LLM-generated personalized advice")
    print("✅ Educational and actionable")
    print("✅ Covers both US and Indian markets")
    print("✅ No API rate limits (uses Groq)")
    print("✅ Focus on empowering users")
    
    print("\n📝 Tool renamed to: financial_education")
    print("   (More accurate description of what it does)")