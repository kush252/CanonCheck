"""
API MANAGER: Centralized, Safe OpenAI API Access

This module provides:
1. STRICT request limits per session
2. Rate limiting (time delays)
3. LLM response caching (saves $$)
4. Request counting and logging
5. Auto-save on error
6. Edge case handling

ALL OpenAI calls in the project should go through this module.
"""

import json
import os
import time
import hashlib
import threading
from typing import Optional, Literal
from dataclasses import dataclass

# Load .env file for local development
from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI

# ============================================================================
# CONFIGURATION - STRICT LIMITS
# ============================================================================

# Initialize client
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# Models
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"

# STRICT LIMITS - These are hard caps that CANNOT be exceeded
MAX_EMBEDDING_CALLS = 600      # For Step 1 (novel chunks)
MAX_LLM_CALLS_STEP2 = 100      # Claim extraction (1 per CSV row)
MAX_LLM_CALLS_STEP3 = 200      # Query expansion (1-2 per claim)
MAX_LLM_CALLS_STEP4 = 1000     # Passage evaluation (most expensive)
MAX_LLM_CALLS_STEP6 = 100      # Rationale generation

# Rate limiting
MIN_DELAY_EMBEDDING = 0.2      # 5 requests/sec max
MIN_DELAY_LLM = 0.3            # ~3 requests/sec max

# Cache files
EMBEDDING_CACHE_FILE = "cache_embeddings.json"
LLM_CACHE_FILE = "cache_llm_responses.json"
REQUEST_LOG_FILE = "request_log.json"

# ============================================================================
# REQUEST TRACKER
# ============================================================================

@dataclass
class RequestStats:
    """Track all API requests in current session."""
    embedding_calls: int = 0
    embedding_cache_hits: int = 0
    llm_calls_step2: int = 0
    llm_calls_step3: int = 0
    llm_calls_step4: int = 0
    llm_calls_step6: int = 0
    llm_cache_hits: int = 0
    total_tokens_used: int = 0
    errors: int = 0


# Global tracker
_stats = RequestStats()
_lock = threading.Lock()

# ============================================================================
# CACHING SYSTEM
# ============================================================================

class ResponseCache:
    """
    Persistent cache for API responses.
    Caches both embeddings and LLM responses.
    """
    
    def __init__(self, cache_file: str):
        self.cache_file = cache_file
        self.cache = self._load()
        self._dirty = False
    
    def _load(self) -> dict:
        """Load cache from disk."""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    cache = json.load(f)
                    print(f"📂 Loaded {len(cache)} cached responses from {self.cache_file}")
                    return cache
            except Exception as e:
                print(f"⚠️ Failed to load cache {self.cache_file}: {e}")
        return {}
    
    def save(self):
        """Save cache to disk."""
        if self._dirty:
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(self.cache, f)
            self._dirty = False
            print(f"💾 Saved {len(self.cache)} responses to {self.cache_file}")
    
    @staticmethod
    def _hash(key: str) -> str:
        """Generate hash key."""
        return hashlib.md5(key.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[any]:
        """Get cached response."""
        key_hash = self._hash(key)
        return self.cache.get(key_hash)
    
    def set(self, key: str, value: any):
        """Cache a response."""
        key_hash = self._hash(key)
        self.cache[key_hash] = value
        self._dirty = True
        
        # Auto-save every 20 entries
        if len(self.cache) % 20 == 0:
            self.save()
    
    def has(self, key: str) -> bool:
        """Check if key is cached."""
        return self._hash(key) in self.cache


# Initialize caches
_embedding_cache = ResponseCache(EMBEDDING_CACHE_FILE)
_llm_cache = ResponseCache(LLM_CACHE_FILE)


# ============================================================================
# SAFE API FUNCTIONS
# ============================================================================

def get_embedding(text: str, allow_api_call: bool = True) -> Optional[list[float]]:
    """
    Get embedding for text, with caching and rate limiting.
    
    Args:
        text: Text to embed
        allow_api_call: If False, only return cached result
    
    Returns:
        Embedding vector or None if limit exceeded
    """
    global _stats
    
    if not text or len(text.strip()) < 3:
        return None
    
    # Normalize text for consistent caching
    text = text.strip()
    
    # Check cache first
    cached = _embedding_cache.get(text)
    if cached is not None:
        with _lock:
            _stats.embedding_cache_hits += 1
        return cached
    
    if not allow_api_call:
        return None
    
    # Check limit
    with _lock:
        if _stats.embedding_calls >= MAX_EMBEDDING_CALLS:
            print(f"\n❌ EMBEDDING LIMIT REACHED ({MAX_EMBEDDING_CALLS})")
            _embedding_cache.save()
            raise RuntimeError(f"Embedding limit exceeded: {MAX_EMBEDDING_CALLS}")
        
        _stats.embedding_calls += 1
        current_call = _stats.embedding_calls
    
    # Rate limiting
    time.sleep(MIN_DELAY_EMBEDDING)
    
    # Status
    print(f"🔄 Embedding {current_call}/{MAX_EMBEDDING_CALLS}", end="\r")
    
    try:
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text
        )
        embedding = response.data[0].embedding
        
        # Cache result
        _embedding_cache.set(text, embedding)
        
        return embedding
        
    except Exception as e:
        with _lock:
            _stats.errors += 1
        _embedding_cache.save()
        print(f"\n❌ Embedding error: {e}")
        raise


def call_llm(
    step: Literal["step2", "step3", "step4", "step6"],
    messages: list[dict],
    cache_key: str,
    temperature: float = 0.1,
    max_tokens: int = 500,
    response_format: dict = None
) -> Optional[str]:
    """
    Make an LLM call with caching and rate limiting.
    
    Args:
        step: Which step is calling (for limit tracking)
        messages: OpenAI messages list
        cache_key: Unique key for caching this request
        temperature: LLM temperature
        max_tokens: Max response tokens
        response_format: Optional response format (e.g., {"type": "json_object"})
    
    Returns:
        LLM response content or None if limit exceeded
    """
    global _stats
    
    # Check cache first
    cached = _llm_cache.get(cache_key)
    if cached is not None:
        with _lock:
            _stats.llm_cache_hits += 1
        return cached
    
    # Check step-specific limits
    with _lock:
        if step == "step2":
            if _stats.llm_calls_step2 >= MAX_LLM_CALLS_STEP2:
                print(f"\n❌ STEP 2 LLM LIMIT REACHED ({MAX_LLM_CALLS_STEP2})")
                _llm_cache.save()
                return None
            _stats.llm_calls_step2 += 1
            limit = MAX_LLM_CALLS_STEP2
            current = _stats.llm_calls_step2
            
        elif step == "step3":
            if _stats.llm_calls_step3 >= MAX_LLM_CALLS_STEP3:
                print(f"\n❌ STEP 3 LLM LIMIT REACHED ({MAX_LLM_CALLS_STEP3})")
                _llm_cache.save()
                return None
            _stats.llm_calls_step3 += 1
            limit = MAX_LLM_CALLS_STEP3
            current = _stats.llm_calls_step3
            
        elif step == "step4":
            if _stats.llm_calls_step4 >= MAX_LLM_CALLS_STEP4:
                print(f"\n❌ STEP 4 LLM LIMIT REACHED ({MAX_LLM_CALLS_STEP4})")
                _llm_cache.save()
                return None
            _stats.llm_calls_step4 += 1
            limit = MAX_LLM_CALLS_STEP4
            current = _stats.llm_calls_step4
            
        elif step == "step6":
            if _stats.llm_calls_step6 >= MAX_LLM_CALLS_STEP6:
                print(f"\n❌ STEP 6 LLM LIMIT REACHED ({MAX_LLM_CALLS_STEP6})")
                _llm_cache.save()
                return None
            _stats.llm_calls_step6 += 1
            limit = MAX_LLM_CALLS_STEP6
            current = _stats.llm_calls_step6
        else:
            raise ValueError(f"Unknown step: {step}")
    
    # Rate limiting
    time.sleep(MIN_DELAY_LLM)
    
    # Status
    print(f"🤖 {step} LLM call {current}/{limit}", end="\r")
    
    try:
        kwargs = {
            "model": LLM_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        if response_format:
            kwargs["response_format"] = response_format
        
        response = client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        
        # Track tokens
        with _lock:
            if hasattr(response, 'usage') and response.usage:
                _stats.total_tokens_used += response.usage.total_tokens
        
        # Cache result
        _llm_cache.set(cache_key, content)
        
        return content
        
    except Exception as e:
        with _lock:
            _stats.errors += 1
        _llm_cache.save()
        print(f"\n❌ LLM error in {step}: {e}")
        return None


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def save_all_caches():
    """Save all caches to disk."""
    _embedding_cache.save()
    _llm_cache.save()
    
    # Also save request log
    log = {
        "embedding_calls": _stats.embedding_calls,
        "embedding_cache_hits": _stats.embedding_cache_hits,
        "llm_calls_step2": _stats.llm_calls_step2,
        "llm_calls_step3": _stats.llm_calls_step3,
        "llm_calls_step4": _stats.llm_calls_step4,
        "llm_calls_step6": _stats.llm_calls_step6,
        "llm_cache_hits": _stats.llm_cache_hits,
        "total_tokens_used": _stats.total_tokens_used,
        "errors": _stats.errors
    }
    with open(REQUEST_LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)
    
    print(f"📋 Saved request log to {REQUEST_LOG_FILE}")


def get_stats() -> dict:
    """Get current request statistics."""
    return {
        "embedding_calls": _stats.embedding_calls,
        "embedding_cache_hits": _stats.embedding_cache_hits,
        "llm_calls_step2": _stats.llm_calls_step2,
        "llm_calls_step3": _stats.llm_calls_step3,
        "llm_calls_step4": _stats.llm_calls_step4,
        "llm_calls_step6": _stats.llm_calls_step6,
        "llm_cache_hits": _stats.llm_cache_hits,
        "total_tokens_used": _stats.total_tokens_used,
        "errors": _stats.errors,
        "embedding_limit": MAX_EMBEDDING_CALLS,
        "llm_limits": {
            "step2": MAX_LLM_CALLS_STEP2,
            "step3": MAX_LLM_CALLS_STEP3,
            "step4": MAX_LLM_CALLS_STEP4,
            "step6": MAX_LLM_CALLS_STEP6
        }
    }


def print_stats():
    """Print current request statistics."""
    stats = get_stats()
    print("\n" + "="*50)
    print("📊 API REQUEST STATISTICS")
    print("="*50)
    print(f"Embedding calls:     {stats['embedding_calls']}/{stats['embedding_limit']}")
    print(f"Embedding cache:     {stats['embedding_cache_hits']} hits")
    print(f"LLM Step 2:          {stats['llm_calls_step2']}/{stats['llm_limits']['step2']}")
    print(f"LLM Step 3:          {stats['llm_calls_step3']}/{stats['llm_limits']['step3']}")
    print(f"LLM Step 4:          {stats['llm_calls_step4']}/{stats['llm_limits']['step4']}")
    print(f"LLM Step 6:          {stats['llm_calls_step6']}/{stats['llm_limits']['step6']}")
    print(f"LLM cache hits:      {stats['llm_cache_hits']}")
    print(f"Total tokens:        {stats['total_tokens_used']}")
    print(f"Errors:              {stats['errors']}")
    print("="*50)


def estimate_cost() -> dict:
    """Estimate API costs based on usage."""
    # Pricing (approximate, as of 2024)
    EMBEDDING_COST_PER_1K = 0.00002  # text-embedding-3-small
    LLM_INPUT_COST_PER_1K = 0.00015  # gpt-4o-mini input
    LLM_OUTPUT_COST_PER_1K = 0.0006  # gpt-4o-mini output
    
    # Rough estimates (actual varies)
    embedding_tokens = _stats.embedding_calls * 500  # avg 500 tokens per chunk
    embedding_cost = (embedding_tokens / 1000) * EMBEDDING_COST_PER_1K
    
    # LLM cost (rough estimate - actual based on tokens used)
    llm_cost = (_stats.total_tokens_used / 1000) * 0.0003  # avg of input/output
    
    return {
        "embedding_cost_usd": round(embedding_cost, 4),
        "llm_cost_usd": round(llm_cost, 4),
        "total_cost_usd": round(embedding_cost + llm_cost, 4)
    }


def reset_stats():
    """Reset all statistics (for testing)."""
    global _stats
    _stats = RequestStats()


# ============================================================================
# SAFETY WRAPPER FOR IMPORTS
# ============================================================================

def check_limits_before_run(
    expected_embeddings: int = 0,
    expected_step2: int = 0,
    expected_step3: int = 0,
    expected_step4: int = 0,
    expected_step6: int = 0
) -> bool:
    """
    Check if expected API calls are within limits before starting.
    
    Returns True if safe to proceed, False otherwise.
    """
    safe = True
    
    if expected_embeddings > MAX_EMBEDDING_CALLS:
        print(f"⚠️ Expected {expected_embeddings} embeddings exceeds limit {MAX_EMBEDDING_CALLS}")
        safe = False
    
    if expected_step2 > MAX_LLM_CALLS_STEP2:
        print(f"⚠️ Expected {expected_step2} Step 2 calls exceeds limit {MAX_LLM_CALLS_STEP2}")
        safe = False
    
    if expected_step3 > MAX_LLM_CALLS_STEP3:
        print(f"⚠️ Expected {expected_step3} Step 3 calls exceeds limit {MAX_LLM_CALLS_STEP3}")
        safe = False
    
    if expected_step4 > MAX_LLM_CALLS_STEP4:
        print(f"⚠️ Expected {expected_step4} Step 4 calls exceeds limit {MAX_LLM_CALLS_STEP4}")
        safe = False
    
    if expected_step6 > MAX_LLM_CALLS_STEP6:
        print(f"⚠️ Expected {expected_step6} Step 6 calls exceeds limit {MAX_LLM_CALLS_STEP6}")
        safe = False
    
    if safe:
        print("✅ Expected API usage is within limits")
    
    return safe


# ============================================================================
# REGISTER CLEANUP ON EXIT
# ============================================================================

import atexit
atexit.register(save_all_caches)


# ============================================================================
# TEST
# ============================================================================

if __name__ == "__main__":
    print("API Manager initialized")
    print_stats()
    
    # Test embedding (will use cache if available)
    test_text = "This is a test embedding"
    result = get_embedding(test_text)
    print(f"Test embedding: {len(result) if result else 0} dimensions")
    
    print_stats()
    print(f"Estimated cost: {estimate_cost()}")
