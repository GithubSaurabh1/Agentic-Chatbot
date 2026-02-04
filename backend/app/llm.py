"""
LLM Factory - Creates the appropriate LLM instance based on configuration.

Supports:
- Groq (Cloud API - fast, rate limited)
- Ollama (Local LLM - no rate limits)

Usage:
    from app.llm import get_llm
    llm = get_llm()  # Returns configured LLM instance
"""

import logging
from langchain_core.language_models.chat_models import BaseChatModel
from app.config import settings

logger = logging.getLogger(__name__)

# Cache the LLM instance to avoid recreating it
_llm_instance: BaseChatModel | None = None


def get_llm() -> BaseChatModel:
    """
    Get the configured LLM instance.
    
    Returns the appropriate LLM based on LLM_PROVIDER setting:
    - 'groq': Uses Groq cloud API
    - 'ollama': Uses local Ollama server
    
    The instance is cached for reuse.
    """
    global _llm_instance
    
    if _llm_instance is not None:
        return _llm_instance
    
    provider = settings.LLM_PROVIDER.lower()
    
    if provider == "ollama":
        _llm_instance = _create_ollama_llm()
    elif provider == "groq":
        _llm_instance = _create_groq_llm()
    else:
        logger.warning(f"Unknown LLM_PROVIDER '{provider}', defaulting to Groq")
        _llm_instance = _create_groq_llm()
    
    return _llm_instance


def _create_groq_llm() -> BaseChatModel:
    """Create Groq LLM instance."""
    from langchain_groq import ChatGroq
    
    if not settings.GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is required when using Groq provider. "
            "Get one at https://console.groq.com/keys"
        )
    
    logger.info(f"[LLM] Initializing Groq with model: {settings.GROQ_MODEL_NAME}")
    
    return ChatGroq(
        model=settings.GROQ_MODEL_NAME,
        groq_api_key=settings.GROQ_API_KEY,
        temperature=settings.MODEL_TEMPERATURE,
        max_tokens=settings.MODEL_MAX_TOKENS,
    )


def _create_ollama_llm() -> BaseChatModel:
    """Create Ollama LLM instance."""
    from langchain_ollama import ChatOllama
    
    logger.info(
        f"[LLM] Initializing Ollama with model: {settings.OLLAMA_MODEL_NAME} "
        f"at {settings.OLLAMA_BASE_URL}"
    )
    
    return ChatOllama(
        model=settings.OLLAMA_MODEL_NAME,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=settings.MODEL_TEMPERATURE,
        # Note: Ollama uses num_predict instead of max_tokens
        num_predict=settings.MODEL_MAX_TOKENS,
    )


def reset_llm():
    """
    Reset the cached LLM instance.
    Useful for testing or when changing providers at runtime.
    """
    global _llm_instance
    _llm_instance = None
    logger.info("[LLM] LLM instance reset")


def get_provider_info() -> dict:
    """Get information about the current LLM provider."""
    provider = settings.LLM_PROVIDER.lower()
    
    if provider == "ollama":
        return {
            "provider": "ollama",
            "model": settings.OLLAMA_MODEL_NAME,
            "base_url": settings.OLLAMA_BASE_URL,
            "rate_limited": False,
        }
    else:
        return {
            "provider": "groq",
            "model": settings.GROQ_MODEL_NAME,
            "rate_limited": True,
        }


# ═══════════════════════════════════════════════════════════════════
# TESTING
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("LLM FACTORY TEST")
    print("=" * 60)
    
    info = get_provider_info()
    print(f"\n📦 Provider: {info['provider']}")
    print(f"🤖 Model: {info['model']}")
    if info['provider'] == 'ollama':
        print(f"🌐 Base URL: {info['base_url']}")
    print(f"⚡ Rate Limited: {info['rate_limited']}")
    
    print("\n🔧 Testing LLM...")
    try:
        llm = get_llm()
        from langchain_core.messages import HumanMessage
        response = llm.invoke([HumanMessage(content="Say 'Hello from RAG Chatbot!' in one line.")])
        print(f"✅ Response: {response.content}")
    except Exception as e:
        print(f"❌ Error: {e}")
