"""
Web search tool using SearxNG.

SearxNG is a privacy-respecting metasearch engine that aggregates
results from multiple search engines (Google, Bing, DuckDuckGo, etc.)


Public Instances:
- https://searx.be
- https://search.sapti.me
- https://searx.tiekoetter.com

Self-host with Docker:
    docker run -d -p 8080:8080 searxng/searxng
"""

import sys
import os

# Add backend directory to sys.path to allow running this file directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from langchain_core.tools import tool
import requests
from app.config import settings

@tool
def web_search(input: str) -> str:
    """
    Search the web for current information, news, facts, and real-time data.
    
    This tool uses SearxNG to search multiple search engines and
    return aggregated results.
    
    Args:
        input: Search query (e.g., "latest AI news", "current events", "facts")
    
    Returns:
        Formatted search results with titles, snippets, and URLs
    
    Example:
        result = web_search.invoke({"input": "Python tutorials"})
        # Returns formatted results with titles and links
    """
    try:
        # Prepare SearxNG API request
        url = f"{settings.SEARXNG_URL}/search"
        
        params = {
            "q": input,                              # Query
            "format": "json",                        # Return JSON
            "language": "en",                        # English results
            "time_range": "",                        # All time (can be: day, week, month, year)
            "safesearch": "0",                       # 0=off, 1=moderate, 2=strict
            "categories": "general"                  # Search category
        }
        
        # Make request to SearxNG
        response = requests.get(
            url,
            params=params,
            timeout=settings.SEARXNG_TIMEOUT,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
        )
        
        # Check if request was successful
        if response.status_code != 200:
            return f"Search error: HTTP {response.status_code}"
        
        # Parse JSON response
        data = response.json()
        results = data.get("results", [])
        
        if not results:
            return f"No search results found for '{input}'."
        
        # Format results
        formatted = []
        for i, result in enumerate(results[:settings.SEARXNG_MAX_RESULTS], 1):
            title = result.get("title", "").strip()
            snippet = result.get("content", "").strip()
            url = result.get("url", "")
            
            # Skip if no content
            if not title and not snippet:
                continue
            
            # Clean up snippet (remove extra spaces and newlines)
            if snippet:
                snippet = " ".join(snippet.split())
                # Truncate if too long
                if len(snippet) > 200:
                    snippet = snippet[:200] + "..."
            
            # Format result
            result_text = f"{i}. **{title}**"
            if snippet:
                result_text += f"\n   {snippet}"
            if url:
                result_text += f"\n   🔗 {url}"
            
            formatted.append(result_text)
        
        if not formatted:
            return f"No detailed results found for '{input}'."
        
        # Return formatted results
        return "\n\n".join(formatted)
    
    except requests.Timeout:
        return f"Search timeout. SearxNG instance at {settings.SEARXNG_URL} is slow or unreachable."
    
    except requests.RequestException as e:
        return f"Search error: {str(e)}. Check if SearxNG instance is running."
    
    except Exception as e:
        return f"Unexpected error during search: {str(e)}"


# ═══════════════════════════════════════════════════════════════════
# TESTING
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Test the web search tool:
    python backend/app/tools/web_search.py
    """
    
    print("=" * 70)
    print("TESTING WEB SEARCH (SearxNG)")
    print("=" * 70)
    
    print(f"\nUsing SearxNG instance: {settings.SEARXNG_URL}")
    print(f"Max results: {settings.SEARXNG_MAX_RESULTS}")
    print(f"Timeout: {settings.SEARXNG_TIMEOUT}s")
    
    # Test query
    test_query = "what is the weather of mumbai"
    print(f"\n📝 Test Query: '{test_query}'")
    print("-" * 70)
    
    try:
        result = web_search.invoke({"input": test_query})
        print(result)
    except Exception as e:
        print(f"❌ Error: {e}")
    
    print("\n" + "=" * 70)
    
    # Instructions if it fails
    print("\n💡 If search fails:")
    print("1. Check .env has: SEARXNG_URL=https://searx.be")
    print("2. Try different public instance:")
    print("   - https://search.sapti.me")
    print("   - https://searx.tiekoetter.com")
    print("3. Self-host with Docker:")
    print("   docker run -d -p 8080:8080 searxng/searxng")
    print("   Then set: SEARXNG_URL=http://localhost:8080")