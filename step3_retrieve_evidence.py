"""
STEP 3: Retrieve Claim-Specific Evidence from the Novel

This module:
1. Takes claims from Step 2
2. Queries embeddings for similarity
3. Retrieves relevant passages per claim
4. Optionally applies query expansion
5. Deduplicates and temporally orders results

SAFETY: All embedding calls go through api_manager with caching.
"""

import json
import os
import hashlib
from dataclasses import dataclass, asdict
from typing import Optional
import numpy as np

# Import centralized API manager
from api_manager import get_embedding, call_llm, save_all_caches, print_stats

# Import from Step 2
from step2_extract_claims import Claim, BackstoryClaims, load_claims

# ============================================================================
# CONFIGURATION
# ============================================================================

# Retrieval settings
TOP_K_PER_QUERY = 5  # Results per query
MAX_EVIDENCE_PER_CLAIM = 8  # After deduplication
USE_QUERY_EXPANSION = False  # Set to True for more API calls but better recall

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class EvidencePassage:
    """A single retrieved passage from the novel."""
    chunk_id: str
    text: str
    token_start: int
    token_end: int
    chapter: Optional[str]
    similarity_score: float


@dataclass
class ClaimEvidence:
    """All evidence passages for a single claim."""
    claim: Claim
    passages: list[EvidencePassage]  # Ordered by token_start (temporal)


# ============================================================================
# QUERY EXPANSION (Optional - uses additional LLM calls)
# ============================================================================

QUERY_EXPANSION_PROMPT = """Given a claim about a character, generate 3 search queries to find relevant passages in a novel.

RULES:
1. Keep queries SHORT (5-15 words each)
2. Focus on BEHAVIORS and EVENTS
3. Include the CHARACTER NAME

OUTPUT FORMAT (strict JSON):
{{"queries": ["query1", "query2", "query3"]}}

CHARACTER: {char}
CLAIM: {claim}
"""

def expand_query(claim: Claim) -> list[str]:
    """
    Expand a claim into multiple retrieval queries.
    SAFE: Uses api_manager with caching.
    """
    queries = [claim.claim_text]  # Always include original
    
    if not USE_QUERY_EXPANSION:
        return queries
    
    cache_key = f"step3_expand_{claim.claim_id}_{hash(claim.claim_text)}"
    
    messages = [
        {
            "role": "system",
            "content": "Generate search queries. Output valid JSON only."
        },
        {
            "role": "user",
            "content": QUERY_EXPANSION_PROMPT.format(
                char=claim.source_char,
                claim=claim.claim_text
            )
        }
    ]
    
    response_text = call_llm(
        step="step3",
        messages=messages,
        cache_key=cache_key,
        temperature=0.3,
        response_format={"type": "json_object"}
    )
    
    if response_text:
        try:
            result = json.loads(response_text)
            expanded = result.get("queries", [])
            queries.extend(expanded[:2])  # Limit to 2 additional
        except json.JSONDecodeError:
            pass
    
    return queries


# ============================================================================
# EVIDENCE RETRIEVAL
# ============================================================================

def retrieve_evidence_simple(
    claim: Claim,
    book_chunks: list[dict]
) -> ClaimEvidence:
    """
    Retrieve evidence using cached embeddings and cosine similarity.
    SAFE: Uses cached embeddings, no new API calls for already embedded chunks.
    """
    if not book_chunks:
        return ClaimEvidence(claim=claim, passages=[])
    
    # Get queries
    queries = expand_query(claim) if USE_QUERY_EXPANSION else [claim.claim_text]
    
    all_scored = {}  # chunk_id -> (chunk, max_similarity)
    
    for query in queries:
        # Get query embedding (cached)
        query_embedding = get_embedding(query)
        if query_embedding is None:
            continue
        
        query_vec = np.array(query_embedding)
        
        # Score all chunks
        for chunk in book_chunks:
            if "embedding" not in chunk:
                continue
            
            chunk_vec = np.array(chunk["embedding"])
            
            # Cosine similarity
            dot = np.dot(query_vec, chunk_vec)
            norm = np.linalg.norm(query_vec) * np.linalg.norm(chunk_vec)
            similarity = float(dot / norm) if norm > 0 else 0.0
            
            chunk_id = chunk["chunk_id"]
            if chunk_id not in all_scored or similarity > all_scored[chunk_id][1]:
                all_scored[chunk_id] = (chunk, similarity)
    
    # Sort by similarity
    sorted_chunks = sorted(all_scored.values(), key=lambda x: x[1], reverse=True)
    
    # Take top K
    top_chunks = sorted_chunks[:TOP_K_PER_QUERY]
    
    # Create passages
    passages = []
    for chunk, similarity in top_chunks:
        passages.append(EvidencePassage(
            chunk_id=chunk["chunk_id"],
            text=chunk["text"],
            token_start=chunk["token_start"],
            token_end=chunk["token_end"],
            chapter=chunk.get("chapter"),
            similarity_score=similarity
        ))
    
    # Sort by temporal position (token_start)
    passages.sort(key=lambda p: p.token_start)
    
    # Limit to max
    passages = passages[:MAX_EVIDENCE_PER_CLAIM]
    
    return ClaimEvidence(claim=claim, passages=passages)


# ============================================================================
# BATCH RETRIEVAL
# ============================================================================

def retrieve_all_evidence(
    backstory_claims: list[BackstoryClaims],
    chunks_with_embeddings: dict[str, list[dict]],  # book_name -> chunks
    output_path: str = None
) -> dict[int, list[ClaimEvidence]]:
    """
    Retrieve evidence for all claims across all rows.
    SAFE: Uses cached embeddings.
    """
    print(f"\n{'='*60}")
    print(f"📖 STEP 3: Retrieving Evidence for Claims")
    print(f"{'='*60}\n")
    
    # Check for cached output
    if output_path and os.path.exists(output_path):
        print(f"📂 Loading cached evidence from {output_path}")
        return load_evidence(output_path)
    
    all_evidence = {}
    total_passages = 0
    total_claims = sum(len(bc.claims) for bc in backstory_claims)
    processed_claims = 0
    
    for bc in backstory_claims:
        row_id = bc.row_id
        book_name = bc.book_name.lower()
        
        book_chunks = chunks_with_embeddings.get(book_name, [])
        
        row_evidence = []
        for claim in bc.claims:
            processed_claims += 1
            print(f"🔍 Retrieving {processed_claims}/{total_claims} claims", end="\r")
            
            evidence = retrieve_evidence_simple(claim, book_chunks)
            row_evidence.append(evidence)
            total_passages += len(evidence.passages)
        
        all_evidence[row_id] = row_evidence
    
    print(f"\n\n✅ Retrieved {total_passages} total passages for {total_claims} claims")
    print(f"📊 Average passages per claim: {total_passages / max(1, total_claims):.1f}")
    
    # Save
    if output_path:
        save_evidence(all_evidence, output_path)
    
    # Save caches
    save_all_caches()
    
    return all_evidence


def save_evidence(all_evidence: dict[int, list[ClaimEvidence]], output_path: str):
    """Save evidence to JSON file."""
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    output_data = {}
    
    for row_id, claim_evidences in all_evidence.items():
        output_data[str(row_id)] = [
            {
                "claim": asdict(ce.claim),
                "passages": [asdict(p) for p in ce.passages]
            }
            for ce in claim_evidences
        ]
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Saved evidence to {output_path}")


def load_evidence(json_path: str) -> dict[int, list[ClaimEvidence]]:
    """Load previously retrieved evidence from JSON file."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    result = {}
    total_passages = 0
    
    for row_id_str, claim_evidences in data.items():
        row_id = int(row_id_str)
        result[row_id] = [
            ClaimEvidence(
                claim=Claim(**ce["claim"]),
                passages=[EvidencePassage(**p) for p in ce["passages"]]
            )
            for ce in claim_evidences
        ]
        total_passages += sum(len(ce.passages) for ce in result[row_id])
    
    print(f"📂 Loaded {total_passages} passages for {len(result)} rows")
    return result


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("⚠️ Step 3 should be run through main_pipeline.py")
    print("This step requires Step 1 (embeddings) and Step 2 (claims) to be complete.")
    print_stats()
