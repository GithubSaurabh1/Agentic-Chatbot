from fastapi import APIRouter, status
from typing import Dict, Any
import time
import psutil
import logging

from app.database import get_db
from app.cache.simple_cache import app_cache
from app.rag.embeddings import get_embedding_model

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health")
async def health_check():
    """
    Basic health check - returns 200 if alive.
    
    Use this for load balancers.
    """
    return {"status": "healthy", "timestamp": time.time()}


@router.get("/health/detailed")
async def detailed_health():
    """
    Detailed health check with component status.
    
    Checks:
    - Database connection
    - Embedding model loaded
    - Cache stats
    - System resources
    """
    
    health = {
        "status": "healthy",
        "timestamp": time.time(),
        "components": {}
    }
    
    # Database check
    try:
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        health["components"]["database"] = {"status": "healthy"}
    except Exception as e:
        health["status"] = "unhealthy"
        health["components"]["database"] = {
            "status": "unhealthy",
            "error": str(e)
        }
    
    # Embedding model check
    try:
        model = get_embedding_model()
        health["components"]["embeddings"] = {
            "status": "healthy",
            "model": "nomic-embed-text-v1.5"
        }
    except Exception as e:
        health["status"] = "degraded"
        health["components"]["embeddings"] = {
            "status": "unhealthy",
            "error": str(e)
        }
    
    # Cache stats
    health["components"]["cache"] = {
        "status": "healthy",
        **app_cache.stats()
    }
    
    # System resources
    health["components"]["system"] = {
        "cpu_percent": psutil.cpu_percent(interval=1),
        "memory_percent": psutil.virtual_memory().percent,
        "disk_percent": psutil.disk_usage('/').percent
    }
    
    return health


@router.get("/metrics")
async def get_metrics():
    """
    Prometheus-compatible metrics endpoint.
    
    Returns metrics in Prometheus format for monitoring.
    """
    
    cache_stats = app_cache.stats()
    
    metrics = f"""
# HELP cache_hits_total Total cache hits
# TYPE cache_hits_total counter
cache_hits_total {cache_stats['hits']}

# HELP cache_misses_total Total cache misses
# TYPE cache_misses_total counter
cache_misses_total {cache_stats['misses']}

# HELP cache_hit_rate Cache hit rate percentage
# TYPE cache_hit_rate gauge
cache_hit_rate {cache_stats['hit_rate']}

# HELP cache_size Current cache size
# TYPE cache_size gauge
cache_size {cache_stats['size']}

# HELP system_cpu_percent CPU usage percentage
# TYPE system_cpu_percent gauge
system_cpu_percent {psutil.cpu_percent()}

# HELP system_memory_percent Memory usage percentage
# TYPE system_memory_percent gauge
system_memory_percent {psutil.virtual_memory().percent}
"""
    
    return metrics.strip()

