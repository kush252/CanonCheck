"""
Create enriched_chunks.json for ALL books in the dataset.

This script:
1. Loads both novels
2. Chunks them with overlapping windows
3. Creates enriched_chunks.json containing BOTH books
"""

import json
from pathlib import Path
import tiktoken

# ============================================================================
# CONFIGURATION
# ============================================================================

BOOKS_DIR = Path("dataset/books")
OUTPUT_FILE = "enriched_chunks.json"

# Chunking parameters
CHUNK_SIZE = 1500  # tokens
OVERLAP = 300  # tokens

# Book registry
BOOK_REGISTRY = {
    "in search of the castaways": BOOKS_DIR / "In search of the castaways.txt",
    "the count of monte cristo": BOOKS_DIR / "The Count of Monte Cristo.txt"
}

# ============================================================================
# FUNCTIONS
# ============================================================================

def load_full_novel_text(book_path: Path) -> str:
    """Load entire novel text."""
    try:
        with open(book_path, "r", encoding="utf-8") as f:
            text = f.read()
    except UnicodeDecodeError:
        with open(book_path, "r", encoding="latin-1") as f:
            text = f.read()
    
    if not text.strip():
        raise ValueError(f"Book file is empty: {book_path}")
    
    return text


def tokenize_text(text: str) -> tuple[list, any]:
    """Convert text to tokens."""
    encoder = tiktoken.encoding_for_model("text-embedding-3-small")
    tokens = encoder.encode(text)
    return tokens, encoder


def chunk_tokens(tokens: list, chunk_size: int = 1500, overlap: int = 300) -> list[dict]:
    """Split tokens into overlapping chunks."""
    assert overlap < chunk_size
    
    chunks = []
    stride = chunk_size - overlap
    total_tokens = len(tokens)
    
    for start in range(0, total_tokens, stride):
        end = min(start + chunk_size, total_tokens)
        token_slice = tokens[start:end]
        
        chunks.append({
            "token_start": start,
            "token_end": end,
            "tokens": token_slice
        })
        
        if end == total_tokens:
            break
    
    return chunks


def decode_chunks(token_chunks: list, encoder) -> list[dict]:
    """Convert token chunks back to text."""
    text_chunks = []
    
    for chunk in token_chunks:
        chunk_text = encoder.decode(chunk["tokens"])
        text_chunks.append({
            "text": chunk_text,
            "token_start": chunk["token_start"],
            "token_end": chunk["token_end"]
        })
    
    return text_chunks


def attach_metadata(text_chunks: list, book_name: str) -> list[dict]:
    """Attach metadata to chunks."""
    enriched = []
    
    for idx, chunk in enumerate(text_chunks):
        enriched.append({
            "chunk_id": f"{book_name}::chunk_{idx}",
            "book_name": book_name,
            "text": chunk["text"],
            "token_start": chunk["token_start"],
            "token_end": chunk["token_end"],
            "chapter": None
        })
    
    return enriched


def process_book(book_name: str, book_path: Path) -> list[dict]:
    """Process a single book into enriched chunks."""
    print(f"\n📖 Processing: {book_name}")
    
    # Load
    text = load_full_novel_text(book_path)
    print(f"   Loaded {len(text):,} characters")
    
    # Tokenize
    tokens, encoder = tokenize_text(text)
    print(f"   Tokenized to {len(tokens):,} tokens")
    
    # Chunk
    token_chunks = chunk_tokens(tokens, CHUNK_SIZE, OVERLAP)
    print(f"   Created {len(token_chunks)} chunks")
    
    # Decode
    text_chunks = decode_chunks(token_chunks, encoder)
    
    # Enrich
    enriched = attach_metadata(text_chunks, book_name)
    
    return enriched


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("📚 Creating enriched_chunks.json for ALL books")
    print("="*60)
    
    all_chunks = []
    
    for book_name, book_path in BOOK_REGISTRY.items():
        if not book_path.exists():
            print(f"⚠️ Book not found: {book_path}")
            continue
        
        chunks = process_book(book_name, book_path)
        all_chunks.extend(chunks)
        print(f"   ✅ Added {len(chunks)} chunks for '{book_name}'")
    
    # Save
    print(f"\n💾 Saving {len(all_chunks)} total chunks to {OUTPUT_FILE}")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False)
    
    # Summary
    print("\n" + "="*60)
    print("✅ COMPLETE!")
    print("="*60)
    
    books_in_output = set(c["book_name"] for c in all_chunks)
    print(f"Books included: {list(books_in_output)}")
    print(f"Total chunks: {len(all_chunks)}")
    
    for book in books_in_output:
        count = sum(1 for c in all_chunks if c["book_name"] == book)
        print(f"   - {book}: {count} chunks")
