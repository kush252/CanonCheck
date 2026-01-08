"""
STEP 1: Ingest and Index Each Novel (Book-Level, Reusable Long-Context Memory)

This script:
1. Loads chunked novel data
2. Embeds chunks using OpenAI (with caching to save $$)
3. Creates Pathway KNNIndex per book
4. Persists embeddings locally for reuse
5. Creates BookIndexStore for cross-row queries
"""

import json
import os
import hashlib
import time
import threading
import pandas as pd
import pathway as pw
from openai import OpenAI
from pathway.stdlib.ml.index import KNNIndex

# ============================================================================
# CONFIGURATION
# ============================================================================

# OpenAI Setup
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536  # Dimension for text-embedding-3-small

# Safety limits (adjust for production)
MAX_ALLOWED_CHUNKS = 600  # Set to 600+ for full run
MAX_API_CALLS = 600      # Hard limit on API calls per run
MIN_DELAY_SECONDS = 0.3  # Rate limiting

# Paths
EMBEDDINGS_CACHE_FILE = "embeddings_cache.json"
BOOK_INDEX_STORE_FILE = "book_index_store.json"

# ============================================================================
# EMBEDDING CACHE (saves money during development)
# ============================================================================

class EmbeddingCache:
    """
    Persistent cache for embeddings to avoid re-calling OpenAI API.
    Keyed by MD5 hash of text content.
    """
    
    def __init__(self, cache_file: str):
        self.cache_file = cache_file
        self.cache = self._load()
        self._lock = threading.Lock()
        self._api_call_count = 0
        self._cache_hit_count = 0
    
    def _load(self) -> dict:
        """Load cache from disk."""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    cache = json.load(f)
                    print(f"📂 Loaded {len(cache)} cached embeddings from {self.cache_file}")
                    return cache
            except Exception as e:
                print(f"⚠️ Failed to load cache: {e}")
        return {}
    
    def save(self):
        """Save cache to disk."""
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump(self.cache, f)
        print(f"💾 Saved {len(self.cache)} embeddings to cache")
    
    @staticmethod
    def _hash(text: str) -> str:
        """Generate hash key for text."""
        return hashlib.md5(text.encode()).hexdigest()
    
    def get_or_embed(self, text: str) -> list[float]:
        """
        Get embedding from cache or call OpenAI API.
        Thread-safe with rate limiting.
        """
        text_hash = self._hash(text)
        
        with self._lock:
            # Check cache first
            if text_hash in self.cache:
                self._cache_hit_count += 1
                return self.cache[text_hash]
            
            # Rate limit check
            self._api_call_count += 1
            if self._api_call_count > MAX_API_CALLS:
                self.save()  # Save before crash
                raise RuntimeError(
                    f"API call limit exceeded ({MAX_API_CALLS}). "
                    f"Cache saved with {len(self.cache)} embeddings."
                )
            
            # Status update
            print(f"🔄 Embedding {self._api_call_count} (cache: {self._cache_hit_count} hits)", end="\r")
            
            # Rate limiting
            time.sleep(MIN_DELAY_SECONDS)
            
            try:
                response = client.embeddings.create(
                    model=EMBEDDING_MODEL,
                    input=text
                )
                embedding = response.data[0].embedding
                
                # Cache the result
                self.cache[text_hash] = embedding
                
                # Auto-save every 10 embeddings
                if self._api_call_count % 10 == 0:
                    self.save()
                
                return embedding
                
            except Exception as e:
                self.save()  # Save before crash
                raise RuntimeError(
                    f"OpenAI API failed at call {self._api_call_count}. Cache saved."
                ) from e
    
    def stats(self) -> dict:
        """Return cache statistics."""
        return {
            "total_cached": len(self.cache),
            "api_calls_this_run": self._api_call_count,
            "cache_hits_this_run": self._cache_hit_count
        }


# Initialize global cache
embedding_cache = EmbeddingCache(EMBEDDINGS_CACHE_FILE)


# ============================================================================
# PATHWAY SCHEMA
# ============================================================================

class BookChunkSchema(pw.Schema):
    chunk_id: str
    book_name: str
    text: str
    token_start: int
    token_end: int
    chapter: str | None


# ============================================================================
# BOOK INDEX STORE (per-book Pathway indices)
# ============================================================================

class BookIndexStore:
    """
    Manages Pathway KNNIndex objects per book.
    
    Structure:
    {
        "The Count of Monte Cristo": PathwayIndex,
        "In Search of the Castaways": PathwayIndex
    }
    """
    
    def __init__(self):
        self.indices = {}
        self.metadata = {}
    
    def add_book(self, book_name: str, index: KNNIndex, chunk_count: int):
        """Add a book's index to the store."""
        self.indices[book_name] = index
        self.metadata[book_name] = {
            "chunk_count": chunk_count,
            "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        print(f"📚 Added '{book_name}' to BookIndexStore ({chunk_count} chunks)")
    
    def get_index(self, book_name: str) -> KNNIndex | None:
        """Retrieve index for a book."""
        return self.indices.get(book_name)
    
    def has_book(self, book_name: str) -> bool:
        """Check if book is already indexed."""
        return book_name in self.indices
    
    def list_books(self) -> list[str]:
        """List all indexed books."""
        return list(self.indices.keys())
    
    def save_metadata(self, filepath: str):
        """Save store metadata (not the indices themselves - Pathway handles that)."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)
        print(f"📋 Saved BookIndexStore metadata to {filepath}")


# Initialize global store
book_index_store = BookIndexStore()


# ============================================================================
# EMBEDDING FUNCTION (uses cache)
# ============================================================================

def embed_text_cached(text: str) -> list[float]:
    """
    Embedding function that uses the global cache.
    This is what Pathway will call via pw.apply().
    """
    return embedding_cache.get_or_embed(text)


# ============================================================================
# MAIN INGESTION LOGIC
# ============================================================================

def ingest_book(chunks_file: str, book_name: str = None):
    """
    Ingest a single book's chunks into Pathway with embeddings.
    
    Args:
        chunks_file: Path to JSON file with chunked data
        book_name: Optional book name filter (if chunks file has multiple books)
    """
    print(f"\n{'='*60}")
    print(f"📖 INGESTING: {chunks_file}")
    print(f"{'='*60}\n")
    
    # Load chunks
    with open(chunks_file, "r", encoding="utf-8") as f:
        all_chunks = json.load(f)
    
    assert isinstance(all_chunks, list) and len(all_chunks) > 0
    print(f"📥 Loaded {len(all_chunks)} total chunks")
    
    # Filter by book if specified
    if book_name:
        all_chunks = [c for c in all_chunks if c.get("book_name") == book_name]
        print(f"🔍 Filtered to {len(all_chunks)} chunks for '{book_name}'")
    
    # Apply chunk limit (for development cost control)
    if len(all_chunks) > MAX_ALLOWED_CHUNKS:
        print(f"⚠️ Limiting from {len(all_chunks)} to {MAX_ALLOWED_CHUNKS} chunks")
        all_chunks = all_chunks[:MAX_ALLOWED_CHUNKS]
    
    # Get unique book name
    detected_book = all_chunks[0].get("book_name", "unknown")
    print(f"📚 Book: {detected_book}")
    
    # Check if already indexed
    if book_index_store.has_book(detected_book):
        print(f"✅ '{detected_book}' already indexed - skipping")
        return book_index_store.get_index(detected_book)
    
    # Create Pathway table
    df = pd.DataFrame(all_chunks)
    book_table = pw.debug.table_from_pandas(df, schema=BookChunkSchema)
    print(f"✅ Created Pathway table with {len(all_chunks)} chunks")
    
    # Add embeddings
    print(f"\n🧠 Computing embeddings...")
    book_table_with_embeddings = book_table.with_columns(
        embedding=pw.apply(embed_text_cached, pw.this.text)
    )
    
    # Build KNN Index
    print(f"\n🔧 Building KNNIndex...")
    book_vector_index = KNNIndex(
        book_table_with_embeddings.embedding,
        book_table_with_embeddings,
        n_dimensions=EMBEDDING_DIM,
        n_and=5
    )
    
    # Force computation (triggers embedding calls) - MUST include embedding column!
    print(f"\n⚡ Executing computation graph...")
    pw.debug.compute_and_print(
        book_table_with_embeddings
            .select(pw.this.chunk_id, pw.this.book_name, pw.this.embedding)
    )
    
    # Add to store
    book_index_store.add_book(detected_book, book_vector_index, len(all_chunks))
    
    # Save cache and metadata
    embedding_cache.save()
    book_index_store.save_metadata(BOOK_INDEX_STORE_FILE)
    
    # Print stats
    stats = embedding_cache.stats()
    print(f"\n{'='*60}")
    print(f"✅ INGESTION COMPLETE")
    print(f"{'='*60}")
    print(f"📊 API calls this run: {stats['api_calls_this_run']}")
    print(f"📊 Cache hits this run: {stats['cache_hits_this_run']}")
    print(f"📊 Total cached embeddings: {stats['total_cached']}")
    print(f"📚 Books in store: {book_index_store.list_books()}")
    
    return book_vector_index


# ============================================================================
# QUERY FUNCTION (for testing)
# ============================================================================

def query_book(book_name: str, query_text: str, k: int = 3):
    """
    Query a book's index for relevant passages.
    
    Args:
        book_name: Name of the book to query
        query_text: The claim or query to search for
        k: Number of results to return
    """
    index = book_index_store.get_index(book_name)
    if not index:
        print(f"❌ Book '{book_name}' not in store. Available: {book_index_store.list_books()}")
        return None
    
    print(f"\n🔍 Querying '{book_name}' for: '{query_text[:50]}...'")
    
    # Embed the query
    query_embedding = embed_text_cached(query_text)
    
    # Query the index
    results = index.get_nearest_items(query_embedding, k=k)
    
    return results


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Ingest the book
    index = ingest_book("enriched_chunks.json")
    
    print("\n" + "="*60)
    print("🎉 Step 1 Complete - Book indexed and ready for queries!")
    print("="*60)
