"""
STEP 4: Reason Over Constraints (Not Surface Text)

This module:
1. Takes claims + evidence passages from Steps 2-3
2. Evaluates each passage against the claim using LLM
3. Assigns support/conflict signals with temporal awareness
4. Outputs claim-level compatibility signals

SAFETY: All LLM calls go through api_manager with strict limits and caching.
This is the MOST EXPENSIVE step - use cached results when possible.
"""

import json
import os
from dataclasses import dataclass, asdict
from typing import Literal, Optional

# Import centralized API manager
from api_manager import call_llm, save_all_caches, print_stats

# Import from other steps
from step2_extract_claims import Claim
from step3_retrieve_evidence import EvidencePassage, ClaimEvidence, load_evidence

# ============================================================================
# DATA CLASSES
# ============================================================================

Verdict = Literal["supports", "contradicts", "neutral"]
Confidence = Literal["low", "medium", "high"]

@dataclass
class PassageSignal:
    """Result of evaluating one passage against one claim."""
    passage_id: str
    verdict: Verdict
    confidence: Confidence
    justification: str
    normalized_position: float  # 0.0 = start, 1.0 = end of novel


@dataclass
class ClaimSignal:
    """Aggregated signal for one claim across all its evidence."""
    claim: Claim
    support_score: float  # 0.0 to 1.0
    conflict_score: float  # 0.0 to 1.0
    passage_signals: list[PassageSignal]
    temporal_flags: dict  # late_conflict, repeated_conflict, etc.
    notes: list[str]


# ============================================================================
# PASSAGE EVALUATION (uses LLM with caching)
# ============================================================================

PASSAGE_EVALUATION_PROMPT = """Evaluate if this passage supports, contradicts, or is neutral regarding a claim about {char}.

CLAIM: "{claim}"
CLAIM TYPE: {claim_type}

PASSAGE:
"{passage}"

RULES:
- "supports" = behavior/events consistent with claim
- "contradicts" = behavior/events violate the claim
- "neutral" = irrelevant or ambiguous

OUTPUT (strict JSON):
{{"verdict": "supports|contradicts|neutral", "confidence": "low|medium|high", "justification": "Brief 1-sentence reason"}}
"""

def evaluate_passage(
    claim: Claim,
    passage: EvidencePassage,
    max_novel_tokens: int
) -> PassageSignal:
    """
    Evaluate a single passage against a claim.
    SAFE: Uses api_manager with caching.
    """
    # Create unique cache key
    cache_key = f"step4_eval_{claim.claim_id}_{passage.chunk_id}_{hash(claim.claim_text[:50])}"
    
    messages = [
        {
            "role": "system",
            "content": "You evaluate novel passages against character claims. Output valid JSON only."
        },
        {
            "role": "user",
            "content": PASSAGE_EVALUATION_PROMPT.format(
                char=claim.source_char,
                claim=claim.claim_text,
                claim_type=claim.claim_type,
                passage=passage.text[:1500]  # Limit passage length
            )
        }
    ]
    
    response_text = call_llm(
        step="step4",
        messages=messages,
        cache_key=cache_key,
        temperature=0.1,
        max_tokens=200,
        response_format={"type": "json_object"}
    )
    
    # Calculate normalized position
    normalized_pos = passage.token_start / max(1, max_novel_tokens)
    
    if not response_text:
        return PassageSignal(
            passage_id=passage.chunk_id,
            verdict="neutral",
            confidence="low",
            justification="Evaluation skipped (limit reached)",
            normalized_position=normalized_pos
        )
    
    try:
        result = json.loads(response_text)
        
        # Validate verdict
        verdict = result.get("verdict", "neutral")
        if verdict not in ["supports", "contradicts", "neutral"]:
            verdict = "neutral"
        
        # Validate confidence
        confidence = result.get("confidence", "low")
        if confidence not in ["low", "medium", "high"]:
            confidence = "low"
        
        return PassageSignal(
            passage_id=passage.chunk_id,
            verdict=verdict,
            confidence=confidence,
            justification=result.get("justification", "")[:200],
            normalized_position=normalized_pos
        )
        
    except json.JSONDecodeError:
        return PassageSignal(
            passage_id=passage.chunk_id,
            verdict="neutral",
            confidence="low",
            justification="Parse error",
            normalized_position=normalized_pos
        )


# ============================================================================
# CLAIM-LEVEL AGGREGATION
# ============================================================================

def aggregate_passage_signals(
    claim: Claim,
    signals: list[PassageSignal]
) -> ClaimSignal:
    """
    Aggregate passage-level signals into a claim-level signal.
    Applies temporal and confidence weighting.
    """
    if not signals:
        return ClaimSignal(
            claim=claim,
            support_score=0.0,
            conflict_score=0.0,
            passage_signals=[],
            temporal_flags={},
            notes=["No evidence passages"]
        )
    
    # Weight mapping
    confidence_weights = {"low": 0.5, "medium": 1.0, "high": 1.5}
    
    # Temporal weighting: late passages matter more
    def temporal_weight(pos: float) -> float:
        if pos < 0.33:
            return 0.5  # Early
        elif pos < 0.67:
            return 1.0  # Mid
        else:
            return 1.5  # Late
    
    # Aggregate scores
    total_support = 0.0
    total_conflict = 0.0
    total_weight = 0.0
    
    conflict_positions = []
    support_positions = []
    
    for signal in signals:
        conf_weight = confidence_weights.get(signal.confidence, 1.0)
        temp_weight = temporal_weight(signal.normalized_position)
        combined_weight = conf_weight * temp_weight
        
        if signal.verdict == "supports":
            total_support += combined_weight
            support_positions.append(signal.normalized_position)
        elif signal.verdict == "contradicts":
            total_conflict += combined_weight
            conflict_positions.append(signal.normalized_position)
        
        total_weight += combined_weight
    
    # Normalize scores
    if total_weight > 0:
        support_score = total_support / total_weight
        conflict_score = total_conflict / total_weight
    else:
        support_score = 0.0
        conflict_score = 0.0
    
    # Detect temporal patterns
    temporal_flags = {
        "late_conflict": any(p > 0.67 for p in conflict_positions),
        "repeated_conflict": len(conflict_positions) >= 2,
        "escalating_conflict": (
            len(conflict_positions) >= 2 and 
            conflict_positions[-1] > conflict_positions[0]
        ) if len(conflict_positions) >= 2 else False,
        "hard_violation": (
            claim.claim_type == "background" and 
            conflict_score > 0.5 and
            any(s.confidence == "high" for s in signals if s.verdict == "contradicts")
        )
    }
    
    # Generate notes
    notes = []
    if temporal_flags["late_conflict"]:
        notes.append("Conflict in later portions of novel")
    if temporal_flags["repeated_conflict"]:
        notes.append(f"Multiple conflicts ({len(conflict_positions)})")
    if temporal_flags["hard_violation"]:
        notes.append("Hard violation of background claim")
    if not notes:
        if conflict_score > support_score:
            notes.append("Overall conflicting evidence")
        elif support_score > conflict_score:
            notes.append("Overall supporting evidence")
        else:
            notes.append("Neutral/ambiguous evidence")
    
    return ClaimSignal(
        claim=claim,
        support_score=support_score,
        conflict_score=conflict_score,
        passage_signals=signals,
        temporal_flags=temporal_flags,
        notes=notes
    )


# ============================================================================
# FULL REASONING PIPELINE
# ============================================================================

def reason_over_claim(
    claim_evidence: ClaimEvidence,
    max_novel_tokens: int
) -> ClaimSignal:
    """
    Full reasoning for a single claim.
    """
    passage_signals = []
    
    for passage in claim_evidence.passages:
        signal = evaluate_passage(
            claim_evidence.claim,
            passage,
            max_novel_tokens
        )
        passage_signals.append(signal)
    
    return aggregate_passage_signals(claim_evidence.claim, passage_signals)


def reason_all_claims(
    all_evidence: dict[int, list[ClaimEvidence]],
    novel_token_counts: dict[str, int],
    output_path: str = None
) -> dict[int, list[ClaimSignal]]:
    """
    Reason over all claims.
    SAFE: Checks cache first, uses api_manager with limits.
    """
    print(f"\n{'='*60}")
    print(f"📖 STEP 4: Reasoning Over Claims")
    print(f"{'='*60}\n")
    
    # Check for cached output
    if output_path and os.path.exists(output_path):
        print(f"📂 Loading cached signals from {output_path}")
        return load_signals(output_path)
    
    # Calculate expected API calls
    total_passages = sum(
        len(p) for ces in all_evidence.values() for ce in ces for p in [ce.passages]
    )
    print(f"⚠️ This will evaluate up to {total_passages} passages (cached results skip API)")
    
    all_signals = {}
    processed = 0
    
    for row_id, claim_evidences in all_evidence.items():
        row_signals = []
        
        for ce in claim_evidences:
            processed += 1
            print(f"🧠 Reasoning {processed} claims", end="\r")
            
            book_name = ce.claim.source_book.lower()
            max_tokens = novel_token_counts.get(book_name, 500000)
            
            signal = reason_over_claim(ce, max_tokens)
            row_signals.append(signal)
        
        all_signals[row_id] = row_signals
    
    # Summary
    conflict_heavy = sum(
        1 for signals in all_signals.values()
        for s in signals if s.conflict_score > s.support_score
    )
    support_heavy = sum(
        1 for signals in all_signals.values()
        for s in signals if s.support_score > s.conflict_score
    )
    
    print(f"\n\n✅ Completed reasoning over {processed} claims")
    print(f"📊 Claims with more conflict: {conflict_heavy}")
    print(f"📊 Claims with more support: {support_heavy}")
    
    # Save
    if output_path:
        save_signals(all_signals, output_path)
    
    # Save caches
    save_all_caches()
    
    return all_signals


def save_signals(all_signals: dict[int, list[ClaimSignal]], output_path: str):
    """Save signals to JSON file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    output_data = {}
    
    for row_id, signals in all_signals.items():
        output_data[str(row_id)] = [
            {
                "claim": asdict(s.claim),
                "support_score": s.support_score,
                "conflict_score": s.conflict_score,
                "temporal_flags": s.temporal_flags,
                "notes": s.notes,
                "passage_signals": [asdict(ps) for ps in s.passage_signals]
            }
            for s in signals
        ]
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Saved signals to {output_path}")


def load_signals(json_path: str) -> dict[int, list[ClaimSignal]]:
    """Load previously computed signals."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    result = {}
    total_claims = 0
    
    for row_id_str, signals in data.items():
        row_id = int(row_id_str)
        result[row_id] = [
            ClaimSignal(
                claim=Claim(**s["claim"]),
                support_score=s["support_score"],
                conflict_score=s["conflict_score"],
                passage_signals=[PassageSignal(**ps) for ps in s["passage_signals"]],
                temporal_flags=s["temporal_flags"],
                notes=s["notes"]
            )
            for s in signals
        ]
        total_claims += len(result[row_id])
    
    print(f"📂 Loaded signals for {total_claims} claims from {len(result)} rows")
    return result


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("⚠️ Step 4 should be run through main_pipeline.py")
    print("This is the most expensive step - uses many LLM calls.")
    print_stats()
