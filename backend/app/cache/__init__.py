from typing import Optional, Any
import hashlib
import json
import time
from collections import OrderedDict
import logging

logger = logging.getLogger(__name__)


class ChatCache:
    """
    LRU cache specifically for chat responses.
    
    Features:
    - Thread-aware (same question in different threads = different cache)
    - TTL support (expire after 5 minutes)
    - LRU eviction (remove least recently used when full)
    """
    
    def __init__(self, max_size: int = 500, default_ttl: int = 300):
        self.cache = OrderedDict()
        self.max_size = max_size
        self.default_ttl = default_ttl
        
        # Statistics
        self.hits = 0
        self.misses = 0
        self.evictions = 0
    
    def _make_key(self, message: str, thread_id: str) -> str:
        """
        Create cache key from message + thread.
        
        Example:
        message: "What is 2+2?"
        thread_id: "abc-123"
        → key: "chat:thread_abc-123:hash_..."
        """
        # Normalize message (lowercase, strip spaces)
        normalized = message.lower().strip()
        
        # Create hash
        content = f"{thread_id}:{normalized}"
        hash_obj = hashlib.md5(content.encode())
        
        return f"chat:thread_{thread_id}:{hash_obj.hexdigest()}"
    
    def get(self, message: str, thread_id: str) -> Optional[dict]:
        """
        Get cached response.
        
        Returns None if:
        - Not in cache
        - Expired
        """
        key = self._make_key(message, thread_id)
        
        if key not in self.cache:
            self.misses += 1
            logger.debug(f"[CACHE] MISS: {key}")
            return None
        
        value, expiry = self.cache[key]
        
        # Check expiry
        if time.time() > expiry:
            del self.cache[key]
            self.misses += 1
            logger.debug(f"[CACHE] EXPIRED: {key}")
            return None
        
        # Move to end (most recently used)
        self.cache.move_to_end(key)
        self.hits += 1
        logger.info(f"[CACHE] HIT: {key}")
        
        return value
    
    def set(self, message: str, thread_id: str, response_data: dict, ttl: Optional[int] = None):
        """
        Cache a response.
        
        Args:
            message: User's message
            thread_id: Thread ID
            response_data: Complete response dict to cache
            ttl: Time to live in seconds (default: 300 = 5 minutes)
        """
        key = self._make_key(message, thread_id)
        expiry = time.time() + (ttl or self.default_ttl)
        
        # Evict oldest if at capacity
        if key not in self.cache and len(self.cache) >= self.max_size:
            evicted_key, _ = self.cache.popitem(last=False)
            self.evictions += 1
            logger.debug(f"[CACHE] EVICTED: {evicted_key}")
        
        self.cache[key] = (response_data, expiry)
        self.cache.move_to_end(key)
        logger.debug(f"[CACHE] SET: {key}")
    
    def invalidate_thread(self, thread_id: str):
        """
        Invalidate all cache entries for a thread.
        
        Use when:
        - User uploads a new document to the thread
        - Thread settings change
        """
        thread_prefix = f"thread_{thread_id}"
        keys_to_remove = [
            key for key in self.cache.keys()
            if thread_prefix in key
        ]
        
        for key in keys_to_remove:
            del self.cache[key]
        
        logger.info(f"[CACHE] Invalidated {len(keys_to_remove)} entries for thread {thread_id}")
    
    def clear(self):
        """Clear all cache."""
        self.cache.clear()
        logger.info("[CACHE] Cleared all entries")
    
    def stats(self) -> dict:
        """Get cache statistics."""
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0
        
        return {
            "size": len(self.cache),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": round(hit_rate, 2)
        }


# Global cache instance
chat_cache = ChatCache(max_size=500, default_ttl=300)