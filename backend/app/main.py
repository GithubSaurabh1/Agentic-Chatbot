from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

# Config & Database
from app.config import settings
from app.database import init_db  # ✅ FIXED NAME
from app.logging_config import setup_logging

# Routers
from app.api import chat, documents, threads, health
from app.api.chat_stream import router as stream_router

# Middleware
from app.middleware.rate_limit import rate_limit_middleware

# ─────────────────────────────────────────────
# 1. Setup Logging
# ─────────────────────────────────────────────

setup_logging(log_level="INFO" if settings.DEBUG else "WARNING")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# 2. Lifecycle Manager
# ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Starting RAG Agentic Chatbot API...")

    # Initialize Database
    init_db()
    logger.info("✓ Database initialized")

    # Warm up embedding model (important for RAG)
    try:
        from app.rag.embeddings import get_embedding_model
        get_embedding_model()
        logger.info("✓ Embedding model loaded")
    except Exception as e:
        logger.warning(f"⚠ Embedding warm-up skipped: {e}")

    yield

    logger.info("🛑 Shutting down...")

# ─────────────────────────────────────────────
# 3. Create App
# ─────────────────────────────────────────────

app = FastAPI(
    title="Agentic RAG Chatbot",
    version="1.0.0",
    lifespan=lifespan,
)

# ─────────────────────────────────────────────
# 4. CORS Middleware
# ─────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# 5. Rate Limiting Middleware
# ─────────────────────────────────────────────

app.middleware("http")(rate_limit_middleware)

# ─────────────────────────────────────────────
# 6. Routers (API v1)
# ─────────────────────────────────────────────

app.include_router(health.router, tags=["health"])

app.include_router(chat.router, prefix="/api/v1/chat", tags=["chat"])
app.include_router(stream_router, prefix="/api/v1/chat", tags=["chat-stream"])

app.include_router(documents.router, prefix="/api/v1/documents", tags=["documents"])
app.include_router(threads.router, prefix="/api/v1/threads", tags=["threads"])

# ─────────────────────────────────────────────
# 7. Root Endpoint
# ─────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "message": "Agentic RAG Chatbot API is running",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
