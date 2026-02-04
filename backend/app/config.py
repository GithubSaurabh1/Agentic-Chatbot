"""
Configuration management for the RAG chatbot.
Loads environment variables and provides settings.

This is the FIRST file to create - all other files depend on this!
"""

import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

# Load environment variables from .env file
load_dotenv()


class Settings(BaseSettings):
    """
    Application settings from environment variables.
    
    This class reads configuration from:
    1. Environment variables
    2. .env file (if present)
    3. Default values (if not provided)
    
    Usage:
        from app.config import settings
        print(settings.GROQ_API_KEY)
    """
    
    # ═══════════════════════════════════════════════════════════════
    # DATABASE CONFIGURATION
    # ═══════════════════════════════════════════════════════════════
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "postgresql://postgres:postgres@localhost:5432/rag_chatbot"
    )
    """PostgreSQL connection string with pgvector support"""
    
    MAX_DB_CONNECTIONS: int = int(os.getenv("MAX_DB_CONNECTIONS", "20"))
    """Maximum number of connections in the database pool"""
    
    # ═══════════════════════════════════════════════════════════════
    # LLM PROVIDER SELECTION
    # ═══════════════════════════════════════════════════════════════
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq")
    """
    LLM provider to use: 'groq' or 'ollama'
    - groq: Cloud API (fast, rate limited)
    - ollama: Local LLM (no rate limits, requires Ollama running)
    """
    
    # ═══════════════════════════════════════════════════════════════
    # GROQ CONFIGURATION (Cloud API)
    # ═══════════════════════════════════════════════════════════════
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    """Groq API key - Get one at https://console.groq.com/keys"""
    
    GROQ_MODEL_NAME: str = os.getenv("GROQ_MODEL_NAME", "llama-3.1-8b-instant")
    """Groq model to use - llama-3.1-8b-instant is fast and good"""
    
    # ═══════════════════════════════════════════════════════════════
    # OLLAMA CONFIGURATION (Local LLM)
    # ═══════════════════════════════════════════════════════════════
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    """Ollama server URL - default is localhost:11434"""
    
    OLLAMA_MODEL_NAME: str = os.getenv("OLLAMA_MODEL_NAME", "qwen2.5:7b")
    """
    Ollama model to use. Recommended options:
    - qwen2.5:7b (Best for RAG - good JSON, instruction following)
    - deepseek-r1:8b (Best for complex reasoning)
    - llama3.1:8b (Good all-rounder)
    """
    
    # ═══════════════════════════════════════════════════════════════
    # COMMON LLM SETTINGS
    # ═══════════════════════════════════════════════════════════════
    MODEL_TEMPERATURE: float = float(os.getenv("MODEL_TEMPERATURE", "0"))
    """Temperature for LLM (0 = deterministic, 1 = creative)"""
    
    MODEL_MAX_TOKENS: int = int(os.getenv("MODEL_MAX_TOKENS", "4096"))
    """Maximum tokens in LLM response"""
    
    # ═══════════════════════════════════════════════════════════════
    # EMBEDDING MODEL CONFIGURATION (UPDATED - nomic-embed-text)
    # ═══════════════════════════════════════════════════════════════
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL",
        "nomic-ai/nomic-embed-text-v1.5"
    )
    """
    Embedding model for text vectors.
    
    nomic-embed-text-v1.5:
    - 768-dimensional vectors (vs 384 for MiniLM)
    - 8192 token context window (vs 512 for MiniLM)
    - Better performance on retrieval tasks
    - Still fast on CPU
    - Trained with contrastive learning
    """
    
    EMBEDDING_DIMENSION: int = 768
    """Dimension of embedding vectors (nomic-embed-text-v1.5 = 768-dim)"""
    
    # ═══════════════════════════════════════════════════════════════
    # RAG CONFIGURATION (UPDATED - Semantic Chunking)
    # ═══════════════════════════════════════════════════════════════
    # Base settings (for small documents)
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "400"))
    """Base chunk size - will be auto-adjusted for large documents"""

    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    """Base overlap - will be auto-adjusted for large documents"""

    # Adaptive thresholds
    SEMANTIC_THRESHOLD: float = float(os.getenv("SEMANTIC_THRESHOLD", "0.65"))
    """
    Similarity threshold for semantic chunking.
    Range: 0.0-1.0, Default: 0.65 (balanced)
    """

    MIN_SIMILARITY_SCORE: float = float(os.getenv("MIN_SIMILARITY_SCORE", "0.25"))
    """
    Minimum similarity for retrieval results.
    Range: 0.0-1.0, Default: 0.35 (permissive for large docs)
    """

    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "0"))
    """
    Number of chunks to retrieve (0 = auto-adaptive).
    Auto mode: 3-5 for small docs, 8-12 for large docs
    """

    MAX_RAG_RETRIES: int = int(os.getenv("MAX_RAG_RETRIES", "2"))
    """Maximum retry attempts if RAG answer is ungrounded"""

    # Document size limits
    MAX_CHAR_LIMIT: int = int(os.getenv("MAX_CHAR_LIMIT", "500000"))
    """Maximum document size in characters (~125k tokens)"""

    # Adaptive chunking thresholds (NEW)
    SMALL_DOC_THRESHOLD: int = 2000
    """Documents < 2K chars use small chunks (300-400)"""

    MEDIUM_DOC_THRESHOLD: int = 10000
    """Documents < 10K chars use medium chunks (500-800)"""

    LARGE_DOC_THRESHOLD: int = 30000
    """Documents < 30K chars use large chunks (800-1200)"""

    # Hierarchical retrieval threshold (NEW)
    HIERARCHICAL_THRESHOLD: int = 20
    """Use two-stage retrieval when doc has 20+ chunks"""
    
    # ═══════════════════════════════════════════════════════════════
    # RAG QUALITY IMPROVEMENTS
    # ═══════════════════════════════════════════════════════════════
    MIN_CHUNK_LENGTH: int = int(os.getenv("MIN_CHUNK_LENGTH", "50"))
    """Minimum chunk length in characters. Shorter chunks are filtered out."""
    
    RELEVANCE_THRESHOLD: float = float(os.getenv("RELEVANCE_THRESHOLD", "0.65"))
    """
    Higher similarity threshold for quality filtering.
    Chunks below this score are deprioritized (but not removed if needed).
    """
    
    USE_CROSS_ENCODER: bool = os.getenv("USE_CROSS_ENCODER", "False").lower() == "true"
    """
    Enable cross-encoder re-ranking for improved precision.
    Adds ~0.5-1s latency but significantly improves result quality.
    Default: False (can be enabled in .env)
    """
    
    CROSS_ENCODER_MODEL: str = os.getenv(
        "CROSS_ENCODER_MODEL",
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    """Cross-encoder model for re-ranking. ~80MB download on first use."""   
    
    # ═══════════════════════════════════════════════════════════════
    # WEB SEARCH CONFIGURATION (SearxNG)
    # ═══════════════════════════════════════════════════════════════
    SEARXNG_URL: str = os.getenv(
        "SEARXNG_URL",
        "http://localhost:8080"  # Public instance - you can change this
    )
    """
    SearxNG instance URL.
    
    Options:
    1. Use public instance: https://searx.be, https://search.sapti.me
    2. Self-host: http://localhost:8080 (recommended for production)
    
    To self-host with Docker:
      docker run -d -p 8080:8080 searxng/searxng
    """
    
    SEARXNG_MAX_RESULTS: int = int(os.getenv("SEARXNG_MAX_RESULTS", "5"))
    """Maximum number of search results to return"""
    
    SEARXNG_TIMEOUT: int = int(os.getenv("SEARXNG_TIMEOUT", "10"))
    """Search request timeout in seconds"""
    
    # ═══════════════════════════════════════════════════════════════
    # EXTERNAL APIs (OPTIONAL)
    # ═══════════════════════════════════════════════════════════════
    TWELVE_DATA_API_KEY: str = os.getenv("TWELVE_DATA_API_KEY", "demo")
    """
    Twelve Data API for global stock prices (US, India, 70+ exchanges).
    Free tier: 800 requests/day, 8 requests/minute
    Get free key at: https://twelvedata.com/apikey
    """
    
    # ═══════════════════════════════════════════════════════════════
    # APPLICATION SETTINGS
    # ═══════════════════════════════════════════════════════════════
    DEBUG: bool = os.getenv("DEBUG", "False").lower() == "true"
    """Enable debug mode - shows more logs"""
    
    CORS_ORIGINS: list = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://localhost:8000"
    ).split(",")
    """Allowed CORS origins for API access"""
    
    # ═══════════════════════════════════════════════════════════════
    # FILE UPLOAD CONFIGURATION
    # ═══════════════════════════════════════════════════════════════
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "10"))
    """Maximum file upload size in megabytes"""
    
    ALLOWED_EXTENSIONS: list = [".pdf", ".txt"]
    """Allowed file extensions for document upload"""
    
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", "./uploads")
    """Directory to store uploaded files temporarily"""
    
    class Config:
        """Pydantic configuration"""
        env_file = ".env"
        case_sensitive = True


# ═══════════════════════════════════════════════════════════════════
# GLOBAL SETTINGS INSTANCE
# ═══════════════════════════════════════════════════════════════════

# Create a single instance that all modules will use
settings = Settings()

# Create upload directory if it doesn't exist
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════
# USAGE EXAMPLES (FOR LEARNING)
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run this file directly to test configuration loading:
    python backend/app/config.py
    """
    
    print("=" * 60)
    print("CONFIGURATION LOADED")
    print("=" * 60)
    
    print(f"\n📊 DATABASE:")
    print(f"  URL: {settings.DATABASE_URL}")
    
    print(f"\n🤖 LLM PROVIDER:")
    print(f"  Active Provider: {settings.LLM_PROVIDER.upper()}")
    
    if settings.LLM_PROVIDER.lower() == "ollama":
        print(f"\n  🦙 OLLAMA (Local):")
        print(f"    Model: {settings.OLLAMA_MODEL_NAME}")
        print(f"    Base URL: {settings.OLLAMA_BASE_URL}")
        print(f"    ✅ No rate limits!")
    else:
        print(f"\n  ⚡ GROQ (Cloud):")
        print(f"    Model: {settings.GROQ_MODEL_NAME}")
        print(f"    API Key Set: {'Yes ✓' if settings.GROQ_API_KEY else 'No ✗ (REQUIRED!)'}")
        print(f"    ⚠️ May hit rate limits")
    
    print(f"\n  Common Settings:")
    print(f"    Temperature: {settings.MODEL_TEMPERATURE}")
    print(f"    Max Tokens: {settings.MODEL_MAX_TOKENS}")
    
    print(f"\n📚 EMBEDDINGS (nomic-embed-text-v1.5):")
    print(f"  Model: {settings.EMBEDDING_MODEL}")
    print(f"  Dimension: {settings.EMBEDDING_DIMENSION}")
    print(f"  Context: 8192 tokens (great for long documents)")
    
    print(f"\n🔍 RAG (SEMANTIC CHUNKING):")
    print(f"  Chunk Size: {settings.CHUNK_SIZE} chars")
    print(f"  Chunk Overlap: {settings.CHUNK_OVERLAP} chars")
    print(f"  Semantic Threshold: {settings.SEMANTIC_THRESHOLD}")
    print(f"  Top-K Retrieval: {settings.TOP_K_RETRIEVAL}")
    print(f"  Max Retries: {settings.MAX_RAG_RETRIES}")
    
    print(f"\n🌐 WEB SEARCH (SearxNG):")
    print(f"  Instance URL: {settings.SEARXNG_URL}")
    print(f"  Max Results: {settings.SEARXNG_MAX_RESULTS}")
    print(f"  Timeout: {settings.SEARXNG_TIMEOUT}s")
    
    print(f"\n⚙️ APP:")
    print(f"  Debug Mode: {settings.DEBUG}")
    print(f"  CORS Origins: {settings.CORS_ORIGINS}")
    print(f"  Upload Dir: {settings.UPLOAD_DIR}")
    print(f"  Max Upload: {settings.MAX_UPLOAD_SIZE_MB}MB")
    
    print("\n" + "=" * 60)
    
    # Validation
    if settings.LLM_PROVIDER.lower() == "groq" and not settings.GROQ_API_KEY:
        print("\n⚠️  WARNING: GROQ_API_KEY not set!")
        print("   Get one at: https://console.groq.com/keys")
        print("   Add it to backend/.env file")
        print("   Or switch to Ollama: LLM_PROVIDER=ollama")
    elif settings.LLM_PROVIDER.lower() == "ollama":
        print("\n✓ Using Ollama (local) - no API key needed!")
        print(f"   Make sure Ollama is running: ollama serve")
        print(f"   And model is pulled: ollama pull {settings.OLLAMA_MODEL_NAME}")
    else:
        print("\n✓ Configuration looks good!")
