"""
MAIN PIPELINE: Complete Backstory Consistency Detection System

This script orchestrates all 6 steps:
1. Ingest & Index Novels (Step 1) - [Run separately in Docker]
2. Extract Claims from Backstories (Step 2)
3. Retrieve Evidence (Step 3)
4. Reason Over Constraints (Step 4)
5. Aggregate to Decision (Step 5)
6. Produce Final Output (Step 6)

SAFETY FEATURES:
- All API calls go through api_manager with strict limits
- LLM responses are cached to avoid duplicate calls
- Request statistics are tracked and logged
- Caches auto-save on exit or error

Usage:
    python main_pipeline.py --mode train    # Process training data
    python main_pipeline.py --mode test     # Process test data
    python main_pipeline.py --mode both     # Full pipeline
"""

import argparse
import json
import os
import hashlib
import pandas as pd
import numpy as np

# Import API manager first for safety
from api_manager import (
    get_embedding, 
    save_all_caches, 
    print_stats, 
    check_limits_before_run,
    estimate_cost
)

# Step 2: Claim Extraction
from step2_extract_claims import (
    extract_all_claims,
    load_claims,
    BackstoryClaims
)

# Step 3: Evidence Retrieval
from step3_retrieve_evidence import (
    retrieve_all_evidence,
    ClaimEvidence,
    load_evidence
)

# Step 4: Constraint Reasoning
from step4_reason_constraints import (
    reason_all_claims,
    ClaimSignal,
    load_signals
)

# Step 5: Decision Aggregation
from step5_aggregate_decision import (
    aggregate_all_decisions,
    evaluate_predictions,
    GlobalDecision,
    load_decisions
)

# Step 6: Final Output
from step6_final_output import (
    create_submission,
    SubmissionRow
)

# ============================================================================
# CONFIGURATION
# ============================================================================

# File paths
TRAIN_CSV = "dataset/train (1).csv"
TEST_CSV = "dataset/test (1).csv"
CHUNKS_FILE = "enriched_chunks.json"
EMBEDDINGS_CACHE = "cache_embeddings.json"

# Output directory
OUTPUT_DIR = "outputs"

# Output file paths
CLAIMS_TRAIN = os.path.join(OUTPUT_DIR, "claims_train.json")
CLAIMS_TEST = os.path.join(OUTPUT_DIR, "claims_test.json")
EVIDENCE_TRAIN = os.path.join(OUTPUT_DIR, "evidence_train.json")
EVIDENCE_TEST = os.path.join(OUTPUT_DIR, "evidence_test.json")
SIGNALS_TRAIN = os.path.join(OUTPUT_DIR, "signals_train.json")
SIGNALS_TEST = os.path.join(OUTPUT_DIR, "signals_test.json")
DECISIONS_TRAIN = os.path.join(OUTPUT_DIR, "decisions_train.json")
DECISIONS_TEST = os.path.join(OUTPUT_DIR, "decisions_test.json")
SUBMISSION_CSV = os.path.join(OUTPUT_DIR, "submission.csv")
SUBMISSION_JSON = os.path.join(OUTPUT_DIR, "submission_with_rationale.json")

# Novel token counts (approximate, for temporal normalization)
NOVEL_TOKEN_COUNTS = {
    "the count of monte cristo": 500000,
    "in search of the castaways": 200000
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def ensure_output_dir():
    """Create output directory if it doesn't exist."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_csv_metadata(csv_path: str) -> tuple[dict, dict]:
    """
    Load CSV and extract metadata.
    
    Returns:
        row_metadata: dict[row_id, {"book_name": ..., "char": ...}]
        ground_truth: dict[row_id, label] (only if label column exists)
    """
    df = pd.read_csv(csv_path)
    
    row_metadata = {}
    ground_truth = {}
    
    for _, row in df.iterrows():
        row_id = int(row["id"])
        row_metadata[row_id] = {
            "book_name": str(row["book_name"]).strip().lower(),
            "char": str(row["char"]).strip()
        }
        
        if "label" in row and pd.notna(row["label"]):
            ground_truth[row_id] = str(row["label"]).strip().lower()
    
    return row_metadata, ground_truth


def load_chunks_with_embeddings() -> dict[str, list[dict]]:
    """
    Load enriched chunks and their cached embeddings.
    
    Returns:
        dict[book_name, list[chunk_with_embedding]]
    """
    print(f"\n📚 Loading chunks with embeddings...")
    
    # Load chunks
    if not os.path.exists(CHUNKS_FILE):
        print(f"❌ Chunks file not found: {CHUNKS_FILE}")
        print("   Please run Step 1 (pathway_ingest.py) first!")
        return {}
    
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        all_chunks = json.load(f)
    
    # Load embedding cache (from api_manager or separate file)
    cache = {}
    for cache_file in [EMBEDDINGS_CACHE, "embeddings_cache.json"]:
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    cache = json.load(f)
                print(f"📂 Loaded {len(cache)} embeddings from {cache_file}")
                break
            except:
                continue
    
    if not cache:
        print("⚠️ No embedding cache found! Run Step 1 first.")
        return {}
    
    # Group by book and attach embeddings
    books = {}
    attached = 0
    
    for chunk in all_chunks:
        book_name = chunk.get("book_name", "unknown").lower()
        text = chunk.get("text", "")
        text_hash = hashlib.md5(text.encode()).hexdigest()
        
        if book_name not in books:
            books[book_name] = []
        
        # Attach embedding if cached
        chunk_with_emb = chunk.copy()
        if text_hash in cache:
            chunk_with_emb["embedding"] = cache[text_hash]
            attached += 1
        
        books[book_name].append(chunk_with_emb)
    
    print(f"✅ Loaded {len(all_chunks)} chunks, {attached} with embeddings")
    for book, chunks in books.items():
        with_emb = sum(1 for c in chunks if "embedding" in c)
        print(f"   - {book}: {len(chunks)} chunks ({with_emb} with embeddings)")
    
    return books


def estimate_api_calls(csv_path: str) -> dict:
    """
    Estimate API calls needed for a CSV file.
    
    Returns dict with expected calls per step.
    """
    df = pd.read_csv(csv_path)
    num_rows = len(df)
    
    # Estimates based on typical values
    avg_claims_per_row = 2
    avg_passages_per_claim = 5
    
    return {
        "step2": num_rows,  # 1 LLM call per row
        "step3": 0,  # Uses cached embeddings, no new calls
        "step4": num_rows * avg_claims_per_row * avg_passages_per_claim,  # Passage evaluations
        "step6": num_rows // 2,  # ~50% contradictions need rationale
        "total_llm": num_rows + num_rows * avg_claims_per_row * avg_passages_per_claim + num_rows // 2
    }


# ============================================================================
# PIPELINE STEPS
# ============================================================================

def run_step2(csv_path: str, output_path: str) -> list[BackstoryClaims]:
    """Step 2: Extract claims from backstories."""
    print("\n" + "="*70)
    print("🔷 STEP 2: Extract Claims from Backstories")
    print("="*70)
    
    claims = extract_all_claims(csv_path, output_path)
    return claims


def run_step3(
    backstory_claims: list[BackstoryClaims],
    chunks_with_embeddings: dict[str, list[dict]],
    output_path: str
) -> dict[int, list[ClaimEvidence]]:
    """Step 3: Retrieve evidence for claims."""
    print("\n" + "="*70)
    print("🔷 STEP 3: Retrieve Evidence for Claims")
    print("="*70)
    
    all_evidence = retrieve_all_evidence(
        backstory_claims,
        chunks_with_embeddings,
        output_path
    )
    return all_evidence


def run_step4(
    all_evidence: dict[int, list[ClaimEvidence]],
    output_path: str
) -> dict[int, list[ClaimSignal]]:
    """Step 4: Reason over constraints."""
    print("\n" + "="*70)
    print("🔷 STEP 4: Reason Over Constraints")
    print("="*70)
    
    all_signals = reason_all_claims(
        all_evidence,
        NOVEL_TOKEN_COUNTS,
        output_path
    )
    return all_signals


def run_step5(
    all_signals: dict[int, list[ClaimSignal]],
    row_metadata: dict,
    output_path: str,
    ground_truth: dict = None
) -> list[GlobalDecision]:
    """Step 5: Aggregate to final decisions."""
    print("\n" + "="*70)
    print("🔷 STEP 5: Aggregate to Final Decisions")
    print("="*70)
    
    decisions = aggregate_all_decisions(all_signals, row_metadata, output_path)
    
    # Evaluate if ground truth available
    if ground_truth:
        print("\n📊 Evaluation against ground truth:")
        metrics = evaluate_predictions(decisions, ground_truth)
        print(f"   Accuracy:  {metrics['accuracy']:.3f}")
        print(f"   Precision: {metrics['precision']:.3f}")
        print(f"   Recall:    {metrics['recall']:.3f}")
        print(f"   F1 Score:  {metrics['f1']:.3f}")
    
    return decisions


def run_step6(decisions: list[GlobalDecision]):
    """Step 6: Create final submission."""
    print("\n" + "="*70)
    print("🔷 STEP 6: Create Final Submission")
    print("="*70)
    
    create_submission(
        decisions,
        csv_output_path=SUBMISSION_CSV,
        json_output_path=SUBMISSION_JSON,
        include_rationale=True
    )


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_full_pipeline(mode: str = "train", skip_check: bool = False):
    """
    Run the complete pipeline.
    
    Args:
        mode: "train", "test", or "both"
        skip_check: Skip pre-run limit check
    """
    ensure_output_dir()
    
    print("\n" + "="*70)
    print("🚀 BACKSTORY CONSISTENCY DETECTION PIPELINE")
    print("="*70)
    print(f"Mode: {mode}")
    print("="*70)
    
    # Pre-run safety check
    if not skip_check:
        if mode in ["train", "both"]:
            estimates = estimate_api_calls(TRAIN_CSV)
            print(f"\n📊 Estimated API calls for training data:")
            print(f"   Step 2 (claim extraction): {estimates['step2']}")
            print(f"   Step 4 (passage reasoning): {estimates['step4']}")
            print(f"   Step 6 (rationales): {estimates['step6']}")
            print(f"   Total LLM calls: ~{estimates['total_llm']}")
        
        if mode in ["test", "both"]:
            estimates = estimate_api_calls(TEST_CSV)
            print(f"\n📊 Estimated API calls for test data:")
            print(f"   Total LLM calls: ~{estimates['total_llm']}")
        
        print("\n⚠️ Cached results will skip API calls!")
    
    # Load embeddings (from Step 1)
    chunks_with_embeddings = load_chunks_with_embeddings()
    
    if not chunks_with_embeddings:
        print("\n❌ Cannot proceed without embeddings.")
        print("   Please run Step 1 (pathway_ingest.py in Docker) first!")
        return
    
    # Process training data
    if mode in ["train", "both"]:
        print("\n\n" + "🔶"*35)
        print("PROCESSING TRAINING DATA")
        print("🔶"*35)
        
        row_metadata, ground_truth = load_csv_metadata(TRAIN_CSV)
        
        # Step 2
        train_claims = run_step2(TRAIN_CSV, CLAIMS_TRAIN)
        
        # Step 3
        train_evidence = run_step3(train_claims, chunks_with_embeddings, EVIDENCE_TRAIN)
        
        # Step 4
        train_signals = run_step4(train_evidence, SIGNALS_TRAIN)
        
        # Step 5
        train_decisions = run_step5(train_signals, row_metadata, DECISIONS_TRAIN, ground_truth)
    
    # Process test data
    if mode in ["test", "both"]:
        print("\n\n" + "🔶"*35)
        print("PROCESSING TEST DATA")
        print("🔶"*35)
        
        row_metadata, _ = load_csv_metadata(TEST_CSV)
        
        # Step 2
        test_claims = run_step2(TEST_CSV, CLAIMS_TEST)
        
        # Step 3
        test_evidence = run_step3(test_claims, chunks_with_embeddings, EVIDENCE_TEST)
        
        # Step 4
        test_signals = run_step4(test_evidence, SIGNALS_TEST)
        
        # Step 5
        test_decisions = run_step5(test_signals, row_metadata, DECISIONS_TEST)
        
        # Step 6
        run_step6(test_decisions)
    
    # Final summary
    print("\n\n" + "="*70)
    print("🎉 PIPELINE COMPLETE!")
    print("="*70)
    
    # Print API stats
    print_stats()
    
    # Estimate cost
    cost = estimate_cost()
    print(f"\n💰 Estimated API cost: ${cost['total_cost_usd']:.4f}")
    
    # Save all caches
    save_all_caches()


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Backstory Consistency Detection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
SAFETY NOTES:
  - All API calls are cached to avoid duplicates
  - Strict limits prevent runaway API usage
  - Run Step 1 (Docker) separately first for embeddings
  
EXAMPLES:
  python main_pipeline.py --mode train     # Train with evaluation
  python main_pipeline.py --mode test      # Test for submission
  python main_pipeline.py --mode both      # Full pipeline
  python main_pipeline.py --clear-cache    # Clear and recompute
        """
    )
    parser.add_argument(
        "--mode",
        choices=["train", "test", "both"],
        default="train",
        help="Which data to process (default: train)"
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Clear intermediate caches and recompute"
    )
    parser.add_argument(
        "--skip-check",
        action="store_true",
        help="Skip pre-run API limit check"
    )
    
    args = parser.parse_args()
    
    if args.clear_cache:
        import shutil
        if os.path.exists(OUTPUT_DIR):
            shutil.rmtree(OUTPUT_DIR)
        print("🗑️ Cleared output cache")
    
    run_full_pipeline(args.mode, args.skip_check)
