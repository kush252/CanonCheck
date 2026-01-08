"""
STEP 6: Produce the Final Submission Output

This module:
1. Takes decisions from Step 5
2. Formats for submission
3. Generates optional rationales (with caching)
4. Outputs final CSV/JSON

SAFETY: Rationale generation uses api_manager with caching.
"""

import json
import csv
import os
from typing import Optional
from dataclasses import dataclass

# Import centralized API manager
from api_manager import call_llm, save_all_caches, print_stats

# Import from other steps
from step5_aggregate_decision import GlobalDecision
from step2_extract_claims import Claim

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class SubmissionRow:
    """Final output row for submission."""
    id: int
    label: int  # 1 = consistent, 0 = contradict
    rationale: Optional[str] = None


# ============================================================================
# RATIONALE GENERATION (uses cached LLM calls)
# ============================================================================

RATIONALE_TEMPLATE = """Write a 1-sentence rationale explaining why this backstory {verdict} the novel.

CHARACTER: {char}
CLAIM: {claim}
REASON: {reason}

OUTPUT: A single sentence starting with the character name. Be specific and evidence-grounded.
"""

def generate_rationale(decision: GlobalDecision) -> str:
    """
    Generate a rationale for the decision.
    SAFE: Uses api_manager with caching.
    """
    # Simple cases - no LLM needed
    if decision.decision == "consistent":
        if not decision.decisive_claim:
            return f"{decision.char}'s backstory is consistent with their portrayal in the novel."
        return f"{decision.char}'s backstory aligns with their behavior and history as shown in the novel."
    
    # For contradictions without decisive claim
    if not decision.decisive_claim:
        return f"{decision.char}'s backstory conflicts with events described in the novel."
    
    # Use LLM for detailed rationale
    cache_key = f"step6_rationale_{decision.row_id}_{hash(decision.decisive_claim.claim_text[:50])}"
    
    messages = [
        {
            "role": "system",
            "content": "You write brief, evidence-grounded rationales. One sentence only."
        },
        {
            "role": "user",
            "content": RATIONALE_TEMPLATE.format(
                verdict="contradicts",
                char=decision.char,
                claim=decision.decisive_claim.claim_text,
                reason=decision.decisive_reason
            )
        }
    ]
    
    response_text = call_llm(
        step="step6",
        messages=messages,
        cache_key=cache_key,
        temperature=0.3,
        max_tokens=100
    )
    
    if response_text:
        return response_text.strip()[:200]  # Limit length
    else:
        # Fallback
        return f"{decision.char}'s backstory contradicts the novel: {decision.decisive_reason}"


# ============================================================================
# SUBMISSION FORMATTING
# ============================================================================

def format_submission(
    decisions: list[GlobalDecision],
    include_rationale: bool = False
) -> list[SubmissionRow]:
    """
    Format decisions for submission.
    """
    print(f"\n{'='*60}")
    print(f"📖 STEP 6: Formatting Final Output")
    print(f"{'='*60}\n")
    
    rows = []
    
    contradict_count = sum(1 for d in decisions if d.decision == "contradict")
    print(f"📊 Generating rationales for {contradict_count} contradictions")
    
    for i, decision in enumerate(decisions):
        print(f"📝 Formatting {i+1}/{len(decisions)}", end="\r")
        
        # Convert decision to label
        label = 1 if decision.decision == "consistent" else 0
        
        # Generate rationale if requested
        rationale = None
        if include_rationale:
            rationale = generate_rationale(decision)
        
        rows.append(SubmissionRow(
            id=decision.row_id,
            label=label,
            rationale=rationale
        ))
    
    print(f"\n\n✅ Formatted {len(rows)} submission rows")
    
    # Save caches
    save_all_caches()
    
    return rows


def save_submission_csv(rows: list[SubmissionRow], output_path: str):
    """Save submission to CSV file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label"])
        
        for row in sorted(rows, key=lambda r: r.id):
            writer.writerow([row.id, row.label])
    
    print(f"💾 Saved submission CSV to {output_path}")


def save_submission_with_rationale(rows: list[SubmissionRow], output_path: str):
    """Save submission with rationales to JSON file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    output_data = [
        {
            "id": row.id,
            "label": row.label,
            "rationale": row.rationale
        }
        for row in sorted(rows, key=lambda r: r.id)
    ]
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Saved submission with rationales to {output_path}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def create_submission(
    decisions: list[GlobalDecision],
    csv_output_path: str,
    json_output_path: str = None,
    include_rationale: bool = True
):
    """
    Create final submission files.
    """
    # Format
    rows = format_submission(decisions, include_rationale=include_rationale)
    
    # Save CSV (required for submission)
    save_submission_csv(rows, csv_output_path)
    
    # Save JSON with rationales (optional)
    if json_output_path and include_rationale:
        save_submission_with_rationale(rows, json_output_path)
    
    # Summary
    consistent = sum(1 for r in rows if r.label == 1)
    contradict = sum(1 for r in rows if r.label == 0)
    
    print(f"\n{'='*60}")
    print(f"🎉 SUBMISSION COMPLETE")
    print(f"{'='*60}")
    print(f"📊 Total rows: {len(rows)}")
    print(f"📊 Consistent (1): {consistent}")
    print(f"📊 Contradict (0): {contradict}")
    print(f"📁 Output: {csv_output_path}")


if __name__ == "__main__":
    print("⚠️ Step 6 should be run through main_pipeline.py")
    print_stats()
