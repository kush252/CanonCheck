"""
STEP 5: Aggregate Claim-Level Signals into Global Consistency Decision

This module:
1. Takes claim-level signals from Step 4
2. Applies claim-type weighting
3. Applies temporal weighting
4. Makes global consistent/contradict decision
5. Identifies the decisive claim for rationale generation
"""

import json
from dataclasses import dataclass, asdict
from typing import Literal, Optional

# Import from other steps
from step2_extract_claims import Claim
from step4_reason_constraints import ClaimSignal

# ============================================================================
# CONFIGURATION
# ============================================================================

# Claim type weights (from the plan)
CLAIM_TYPE_WEIGHTS = {
    "background": 2.0,   # Very High - hard constraints, timeline
    "belief": 1.5,       # High - shapes all behavior
    "trait": 1.0,        # Medium - can evolve
    "goal": 1.2          # Medium-High - decision patterns
}

# Decision thresholds (tunable on training data)
# LOWERED: LLM is conservative, so even small conflict scores matter
HARD_VIOLATION_THRESHOLD = 0.3  # Auto-contradict if any high-weight claim exceeds this
GLOBAL_CONFLICT_THRESHOLD = 0.05  # Overall weighted conflict threshold (very low)

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class GlobalDecision:
    """Final decision for one CSV row."""
    row_id: int
    book_name: str
    char: str
    decision: Literal["consistent", "contradict"]
    global_conflict_score: float
    global_support_score: float
    decisive_claim: Optional[Claim]
    decisive_reason: str
    all_claim_signals: list[dict]  # For debugging/analysis


# ============================================================================
# AGGREGATION LOGIC (Substeps 5.4-5.6)
# ============================================================================

def aggregate_to_decision(
    row_id: int,
    book_name: str,
    char: str,
    claim_signals: list[ClaimSignal]
) -> GlobalDecision:
    """
    Aggregate claim-level signals into a global decision.
    
    Logic (from plan):
    1. If any Very High weight claim has hard/late conflict → contradict
    2. Else if weighted_conflict_sum > threshold → contradict
    3. Else → consistent
    """
    if not claim_signals:
        # No claims extracted = assume consistent (no evidence of conflict)
        return GlobalDecision(
            row_id=row_id,
            book_name=book_name,
            char=char,
            decision="consistent",
            global_conflict_score=0.0,
            global_support_score=0.0,
            decisive_claim=None,
            decisive_reason="No claims could be extracted from backstory",
            all_claim_signals=[]
        )
    
    # Step 1: Check for hard violations (auto-contradict)
    for signal in claim_signals:
        claim_weight = CLAIM_TYPE_WEIGHTS.get(signal.claim.claim_type, 1.0)
        
        # Hard violation on high-weight claims
        is_hard = (
            signal.temporal_flags.get("hard_violation", False) or
            (signal.temporal_flags.get("late_conflict", False) and 
             signal.conflict_score > 0.6)
        )
        
        if claim_weight >= 1.5 and is_hard:
            return GlobalDecision(
                row_id=row_id,
                book_name=book_name,
                char=char,
                decision="contradict",
                global_conflict_score=signal.conflict_score,
                global_support_score=signal.support_score,
                decisive_claim=signal.claim,
                decisive_reason=f"Hard violation of {signal.claim.claim_type} claim: {signal.notes[0] if signal.notes else 'conflict detected'}",
                all_claim_signals=[_signal_to_dict(s) for s in claim_signals]
            )
    
    # Step 2: Compute weighted aggregation
    total_weighted_conflict = 0.0
    total_weighted_support = 0.0
    total_weight = 0.0
    
    max_conflict_signal = None
    max_weighted_conflict = 0.0
    
    for signal in claim_signals:
        weight = CLAIM_TYPE_WEIGHTS.get(signal.claim.claim_type, 1.0)
        
        # Apply temporal boost for late conflicts
        temporal_boost = 1.0
        if signal.temporal_flags.get("late_conflict", False):
            temporal_boost = 1.3
        if signal.temporal_flags.get("repeated_conflict", False):
            temporal_boost *= 1.2
        
        weighted_conflict = signal.conflict_score * weight * temporal_boost
        weighted_support = signal.support_score * weight
        
        total_weighted_conflict += weighted_conflict
        total_weighted_support += weighted_support
        total_weight += weight
        
        # Track maximum conflict for decisive claim
        if weighted_conflict > max_weighted_conflict:
            max_weighted_conflict = weighted_conflict
            max_conflict_signal = signal
    
    # Normalize
    if total_weight > 0:
        normalized_conflict = total_weighted_conflict / total_weight
        normalized_support = total_weighted_support / total_weight
    else:
        normalized_conflict = 0.0
        normalized_support = 0.0
    
    # Step 3: Make decision
    if normalized_conflict > GLOBAL_CONFLICT_THRESHOLD:
        decision = "contradict"
        decisive_claim = max_conflict_signal.claim if max_conflict_signal else None
        decisive_reason = (
            max_conflict_signal.notes[0] if max_conflict_signal and max_conflict_signal.notes
            else "Accumulated conflict evidence exceeds threshold"
        )
    else:
        decision = "consistent"
        decisive_claim = None
        decisive_reason = "No significant conflicts detected"
    
    return GlobalDecision(
        row_id=row_id,
        book_name=book_name,
        char=char,
        decision=decision,
        global_conflict_score=normalized_conflict,
        global_support_score=normalized_support,
        decisive_claim=decisive_claim,
        decisive_reason=decisive_reason,
        all_claim_signals=[_signal_to_dict(s) for s in claim_signals]
    )


def _signal_to_dict(signal: ClaimSignal) -> dict:
    """Convert ClaimSignal to dictionary for JSON serialization."""
    return {
        "claim_id": signal.claim.claim_id,
        "claim_text": signal.claim.claim_text,
        "claim_type": signal.claim.claim_type,
        "support_score": signal.support_score,
        "conflict_score": signal.conflict_score,
        "temporal_flags": signal.temporal_flags,
        "notes": signal.notes
    }


# ============================================================================
# BATCH AGGREGATION
# ============================================================================

def aggregate_all_decisions(
    all_signals: dict[int, list[ClaimSignal]],
    row_metadata: dict[int, dict],  # row_id -> {"book_name": ..., "char": ...}
    output_path: str = None
) -> list[GlobalDecision]:
    """
    Aggregate decisions for all rows.
    
    Args:
        all_signals: Signals from Step 4
        row_metadata: Basic info per row
        output_path: Optional path to save results
    
    Returns:
        List of GlobalDecision objects
    """
    print(f"\n{'='*60}")
    print(f"📖 STEP 5: Aggregating to Final Decisions")
    print(f"{'='*60}\n")
    
    decisions = []
    
    for row_id, signals in all_signals.items():
        metadata = row_metadata.get(row_id, {})
        book_name = metadata.get("book_name", "unknown")
        char = metadata.get("char", "unknown")
        
        decision = aggregate_to_decision(row_id, book_name, char, signals)
        decisions.append(decision)
    
    # Summary
    consistent_count = sum(1 for d in decisions if d.decision == "consistent")
    contradict_count = sum(1 for d in decisions if d.decision == "contradict")
    
    print(f"✅ Processed {len(decisions)} rows")
    print(f"📊 Consistent: {consistent_count} ({100*consistent_count/len(decisions):.1f}%)")
    print(f"📊 Contradict: {contradict_count} ({100*contradict_count/len(decisions):.1f}%)")
    
    # Save if output path provided
    if output_path:
        save_decisions(decisions, output_path)
    
    return decisions


def save_decisions(decisions: list[GlobalDecision], output_path: str):
    """Save decisions to JSON file."""
    output_data = [
        {
            "row_id": d.row_id,
            "book_name": d.book_name,
            "char": d.char,
            "decision": d.decision,
            "global_conflict_score": d.global_conflict_score,
            "global_support_score": d.global_support_score,
            "decisive_claim": asdict(d.decisive_claim) if d.decisive_claim else None,
            "decisive_reason": d.decisive_reason,
            "all_claim_signals": d.all_claim_signals
        }
        for d in decisions
    ]
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Saved decisions to {output_path}")


def load_decisions(json_path: str) -> list[GlobalDecision]:
    """Load previously computed decisions from JSON file."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    result = []
    for item in data:
        decisive_claim = Claim(**item["decisive_claim"]) if item["decisive_claim"] else None
        
        decision = GlobalDecision(
            row_id=item["row_id"],
            book_name=item["book_name"],
            char=item["char"],
            decision=item["decision"],
            global_conflict_score=item["global_conflict_score"],
            global_support_score=item["global_support_score"],
            decisive_claim=decisive_claim,
            decisive_reason=item["decisive_reason"],
            all_claim_signals=item["all_claim_signals"]
        )
        result.append(decision)
    
    return result


# ============================================================================
# EVALUATION (compare to ground truth)
# ============================================================================

def evaluate_predictions(
    decisions: list[GlobalDecision],
    ground_truth: dict[int, str]  # row_id -> "consistent" or "contradict"
) -> dict:
    """
    Evaluate predictions against ground truth labels.
    
    Returns accuracy and confusion matrix.
    """
    correct = 0
    total = 0
    
    tp = fp = tn = fn = 0  # For contradict as positive class
    
    for decision in decisions:
        if decision.row_id not in ground_truth:
            continue
        
        gt = ground_truth[decision.row_id]
        pred = decision.decision
        
        total += 1
        if pred == gt:
            correct += 1
        
        # Confusion matrix (contradict = positive)
        if gt == "contradict" and pred == "contradict":
            tp += 1
        elif gt == "consistent" and pred == "contradict":
            fp += 1
        elif gt == "consistent" and pred == "consistent":
            tn += 1
        elif gt == "contradict" and pred == "consistent":
            fn += 1
    
    accuracy = correct / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn
        },
        "total": total
    }


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("Step 5 requires Steps 1-4 to be complete.")
    print("Run the main pipeline instead.")
