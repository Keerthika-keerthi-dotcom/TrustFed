"""API keys (stored only as SHA-256 hashes), roles, and a simple per-key rate limiter."""
import hashlib, secrets, threading, time


def new_key() -> str:
    return "tf_" + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class RateLimiter:
    """Token bucket per identity. rate = requests per minute."""

    def __init__(self, per_minute: int = 600):
        self.rate = per_minute / 60.0
        self.cap = float(per_minute)
        self.b = {}
        self.lock = threading.Lock()

    def allow(self, ident) -> bool:
        now = time.monotonic()
        with self.lock:
            tokens, last = self.b.get(ident, (self.cap, now))
            tokens = min(self.cap, tokens + (now - last) * self.rate)
            if tokens < 1:
                self.b[ident] = (tokens, now)
                return False
            self.b[ident] = (tokens - 1, now)
            return True
