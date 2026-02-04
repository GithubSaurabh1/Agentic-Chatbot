from fastapi import Request
from fastapi.responses import JSONResponse
import time
from collections import defaultdict
from asyncio import Lock

class RateLimiter:
    def __init__(self, rpm: int = 60):
        self.rpm = rpm
        self.requests = defaultdict(list)
        self.lock = Lock()

    async def is_allowed(self, client_id: str) -> bool:
        async with self.lock:
            now = time.time()
            self.requests[client_id] = [
                t for t in self.requests[client_id] if t > now - 60
            ]
            if len(self.requests[client_id]) >= self.rpm:
                return False
            self.requests[client_id].append(now)
            return True


rate_limiter = RateLimiter()


async def rate_limit_middleware(request: Request, call_next):
    client_id = request.client.host

    if not await rate_limiter.is_allowed(client_id):
        return JSONResponse(
            status_code=429,
            content={"error": "Rate limit exceeded"},
        )

    return await call_next(request)
