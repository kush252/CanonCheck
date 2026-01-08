"""
STEP 2: Extract Atomic, Testable Claims from CSV Backstory Content

This module:
1. Loads CSV data (train/test)
2. Normalizes backstory text
3. Uses LLM to extract atomic claims (with caching and limits)
4. Categorizes claims (background, trait, belief, goal)
5. Outputs structured claims per row

SAFETY: All LLM calls go through api_manager with strict limits.
"""

import json
import os
import re
from dataclasses import dataclass, asdict
from typing import Literal
import pandas as pd

# Import centralized API manager
from api_manager import call_llm, save_all_caches, print_stats

# ============================================================================
# DATA CLASSES
# ============================================================================

# Claim types matching the plan
ClaimType = Literal["background", "trait", "belief", "goal"]


@dataclass
class Claim:
    """A single atomic, testable claim extracted from a backstory."""
    claim_id: str
    claim_text: str
    claim_type: ClaimType
    strength: Literal["strong", "weak"]
    source_row_id: int
    source_book: str
    source_char: str


@dataclass
class BackstoryClaims:
    """All claims extracted from a single CSV row."""
    row_id: int
    book_name: str
    char: str
    original_content: str
    claims: list[Claim]


# ============================================================================
# TEXT NORMALIZATION (Substep 2.1)
# ============================================================================

def normalize_backstory(text: str) -> str:
    """
    Light preprocessing of backstory text.
    - Remove extra whitespace
    - Normalize punctuation
    - Preserve semantic meaning
    """
    if not text or pd.isna(text):
        return ""
    
    # Convert to string
    text = str(text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Fix common punctuation issues
    text = re.sub(r'\s+([.,;:!?])', r'\1', text)
    
    return text


# ============================================================================
# CLAIM EXTRACTION (Substep 2.2 - LLM-assisted with caching)
# ============================================================================

CLAIM_EXTRACTION_PROMPT = """You are an expert at analyzing character backstories and extracting testable claims.

Given a backstory about a character from a novel, extract atomic, testable claims.

RULES:
1. Each claim must be ATOMIC (one constraint per claim)
2. Claims must be TESTABLE against the novel
3. Break compound statements into separate claims
4. Categorize each claim into exactly one type:
   - "background": Past events, timeline facts, family history
   - "trait": Psychological tendencies, behavioral patterns
   - "belief": Worldviews, values, assumptions about the world
   - "goal": Long-term motivations, end-states they seek

5. Rate strength as:
   - "strong": Explicit, verifiable against specific events
   - "weak": Implicit, requires interpretation

OUTPUT FORMAT (strict JSON):
{
  "claims": [
    {
      "claim_text": "...",
      "claim_type": "background|trait|belief|goal",
      "strength": "strong|weak"
    }
  ]
}

If no meaningful claims can be extracted, return: {"claims": []}

BACKSTORY:
"""

def extract_claims_llm(content: str, row_id: int, book_name: str, char: str) -> list[Claim]:
    """
    Use LLM to extract atomic claims from backstory content.
    
    SAFE: Uses api_manager with caching and limits.
    """
    if not content or len(content.strip()) < 10:
        return []
    
    # Create cache key based on content
    cache_key = f"step2_claims_{row_id}_{hash(content)}"
    
    # Prepare messages
    messages = [
        {
            "role": "system",
            "content": "You extract atomic claims from character backstories. Output valid JSON only."
        },
        {
            "role": "user", 
            "content": CLAIM_EXTRACTION_PROMPT + content
        }
    ]
    
    # Call LLM through api_manager (cached + rate limited)
    response_text = call_llm(
        step="step2",
        messages=messages,
        cache_key=cache_key,
        temperature=0.1,
        response_format={"type": "json_object"}
    )
    
    if not response_text:
        print(f"⚠️ No response for row {row_id}")
        return []
    
    try:
        result = json.loads(response_text)
        claims = []
        
        for i, claim_data in enumerate(result.get("claims", [])):
            # Validate claim_type
            claim_type = claim_data.get("claim_type", "trait")
            if claim_type not in ["background", "trait", "belief", "goal"]:
                claim_type = "trait"  # Default
            
            # Validate strength
            strength = claim_data.get("strength", "weak")
            if strength not in ["strong", "weak"]:
                strength = "weak"
            
            claim = Claim(
                claim_id=f"R{row_id}_C{i+1}",
                claim_text=claim_data.get("claim_text", ""),
                claim_type=claim_type,
                strength=strength,
                source_row_id=row_id,
                source_book=book_name,
                source_char=char
            )
            claims.append(claim)
        
        return claims
        
    except json.JSONDecodeError as e:
        print(f"⚠️ JSON parse error for row {row_id}: {e}")
        return []


# ============================================================================
# MAIN EXTRACTION PIPELINE
# ============================================================================

def process_csv_row(row: pd.Series) -> BackstoryClaims:
    """
    Process a single CSV row and extract all claims.
    """
    row_id = int(row["id"])
    book_name = str(row["book_name"]).strip().lower()
    char = str(row["char"]).strip()
    content = normalize_backstory(row.get("content", ""))
    
    claims = extract_claims_llm(content, row_id, book_name, char)
    
    return BackstoryClaims(
        row_id=row_id,
        book_name=book_name,
        char=char,
        original_content=content,
        claims=claims
    )


def extract_all_claims(csv_path: str, output_path: str = None) -> list[BackstoryClaims]:
    """
    Process entire CSV file and extract claims from all rows.
    
    SAFE: Checks for cached output first to avoid re-processing.
    """
    print(f"\n{'='*60}")
    print(f"📖 STEP 2: Extracting Claims from {csv_path}")
    print(f"{'='*60}\n")
    
    # Check for cached output first
    if output_path and os.path.exists(output_path):
        print(f"📂 Loading cached claims from {output_path}")
        return load_claims(output_path)
    
    df = pd.read_csv(csv_path)
    print(f"📥 Loaded {len(df)} rows")
    print(f"⚠️ This will make up to {len(df)} LLM calls (cached results skip API)")
    
    all_backstory_claims = []
    total_claims = 0
    processed = 0
    
    for _, row in df.iterrows():
        processed += 1
        print(f"📝 Processing row {processed}/{len(df)}", end="\r")
        
        backstory_claims = process_csv_row(row)
        all_backstory_claims.append(backstory_claims)
        total_claims += len(backstory_claims.claims)
    
    print(f"\n\n✅ Extracted {total_claims} claims from {len(df)} rows")
    print(f"📊 Average claims per row: {total_claims / len(df):.1f}")
    
    # Summary by claim type
    type_counts = {"background": 0, "trait": 0, "belief": 0, "goal": 0}
    for bc in all_backstory_claims:
        for claim in bc.claims:
            type_counts[claim.claim_type] = type_counts.get(claim.claim_type, 0) + 1
    
    print(f"\n📊 Claims by type:")
    for ctype, count in type_counts.items():
        print(f"   {ctype}: {count}")
    
    # Save output
    if output_path:
        output_data = [
            {
                "row_id": bc.row_id,
                "book_name": bc.book_name,
                "char": bc.char,
                "original_content": bc.original_content,
                "claims": [asdict(c) for c in bc.claims]
            }
            for bc in all_backstory_claims
        ]
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Saved claims to {output_path}")
    
    # Save API caches
    save_all_caches()
    
    return all_backstory_claims


def load_claims(json_path: str) -> list[BackstoryClaims]:
    """Load previously extracted claims from JSON file."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    result = []
    for item in data:
        claims = [
            Claim(**c) for c in item["claims"]
        ]
        bc = BackstoryClaims(
            row_id=item["row_id"],
            book_name=item["book_name"],
            char=item["char"],
            original_content=item["original_content"],
            claims=claims
        )
        result.append(bc)
    
    print(f"📂 Loaded {sum(len(bc.claims) for bc in result)} claims from {len(result)} rows")
    return result


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("⚠️ Step 2 should be run through main_pipeline.py for proper limits")
    print("Running standalone for testing...")
    
    # Extract claims from training data
    train_claims = extract_all_claims(
        csv_path="dataset/train (1).csv",
        output_path="outputs/claims_train.json"
    )
    
    print("\n" + "="*60)
    print("🎉 Step 2 Complete - Claims extracted!")
    print("="*60)
    
    # Print API stats
    print_stats()
    
    # Show sample
    if train_claims and train_claims[0].claims:
        sample = train_claims[0]
        print(f"\n📋 Sample (Row {sample.row_id}):")
        print(f"   Character: {sample.char}")
        print(f"   Content: {sample.original_content[:100]}...")
        print(f"   Claims extracted: {len(sample.claims)}")
        for claim in sample.claims[:3]:
            print(f"     - [{claim.claim_type}] {claim.claim_text}")
