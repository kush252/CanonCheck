# 📚 CanonCheck - Novel Backstory Consistency Detection

A multi-step AI pipeline that evaluates whether character backstories are **consistent** or **contradictory** with the events described in their source novels.

## 🎯 Problem Statement

Given a character backstory (fan-written or AI-generated), determine if it aligns with what actually happens in the novel. This is a binary classification task:
- **Consistent (1)**: The backstory matches the novel's events
- **Contradict (0)**: The backstory conflicts with the novel's events

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        STEP 1: Novel Ingestion                          │
│  ┌─────────────┐    ┌──────────────┐    ┌─────────────────────────────┐ │
│  │ Novel .txt  │───▶│ Chunk (1500  │───▶│ OpenAI Embeddings          │ │
│  │ files       │    │ tokens each) │    │ (text-embedding-3-small)   │ │
│  └─────────────┘    └──────────────┘    └─────────────────────────────┘ │
│                                                     │                    │
│                                                     ▼                    │
│                                         ┌─────────────────────────────┐ │
│                                         │ Pathway KNNIndex per book   │ │
│                                         │ + embeddings_cache.json     │ │
│                                         └─────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
                                          │
                                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    STEP 2: Claim Extraction                             │
│  ┌─────────────┐    ┌──────────────────────────────────────────────┐   │
│  │ CSV with    │───▶│ GPT-4o-mini extracts atomic claims:          │   │
│  │ backstories │    │ • background (past events, timeline)         │   │
│  └─────────────┘    │ • trait (behavioral patterns)                │   │
│                     │ • belief (worldviews, values)                │   │
│                     │ • goal (motivations)                         │   │
│                     └──────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
                                          │
                                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    STEP 3: Evidence Retrieval                           │
│  ┌─────────────┐    ┌──────────────────────────────────────────────┐   │
│  │ Claims      │───▶│ Embed claim text                             │   │
│  └─────────────┘    │ Cosine similarity search against novel chunks│   │
│                     │ Return TOP-K passages per claim              │   │
│                     │ Order by temporal position (token_start)     │   │
│                     └──────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
                                          │
                                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    STEP 4: Constraint Reasoning                         │
│  ┌─────────────┐    ┌──────────────────────────────────────────────┐   │
│  │ Claim +     │───▶│ GPT-4o-mini evaluates each passage:          │   │
│  │ Passages    │    │ verdict: supports | contradicts | neutral    │   │
│  └─────────────┘    │ confidence: low | medium | high              │   │
│                     │                                              │   │
│                     │ Aggregates with temporal weighting:          │   │
│                     │ • Late conflicts weighted 1.5x               │   │
│                     │ • Repeated conflicts weighted 1.2x           │   │
│                     └──────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
                                          │
                                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    STEP 5: Decision Aggregation                         │
│  ┌─────────────┐    ┌──────────────────────────────────────────────┐   │
│  │ All claim   │───▶│ Claim-type weighting:                        │   │
│  │ signals     │    │ • background: 2.0x (hard constraints)        │   │
│  └─────────────┘    │ • belief: 1.5x                               │   │
│                     │ • goal: 1.2x                                 │   │
│                     │ • trait: 1.0x                                │   │
│                     │                                              │   │
│                     │ If weighted_conflict > threshold → CONTRADICT│   │
│                     │ Else → CONSISTENT                            │   │
│                     └──────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
                                          │
                                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    STEP 6: Final Output                                 │
│  ┌───────────────────────────────────────────────────────────────────┐ │
│  │ submission.csv: id, label (0 or 1)                                │ │
│  │ submission_with_rationale.json: includes explanations             │ │
│  └───────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
```

## 📊 Results

### Training Data Evaluation

| Metric | Value |
|--------|-------|
| **Accuracy** | **65.00%** |
| Precision | 57.14% |
| Recall | 13.79% |
| F1 Score | 22.22% |

### Confusion Matrix

|  | Predicted Consistent | Predicted Contradict |
|--|---------------------|---------------------|
| **Actual Consistent** | 48 (TN) | 3 (FP) |
| **Actual Contradict** | 25 (FN) | 4 (TP) |

### Test Data Predictions

| Decision | Count | Percentage |
|----------|-------|------------|
| Consistent | 55 | 91.7% |
| Contradict | 5 | 8.3% |

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Vector Indexing** | [Pathway](https://pathway.com/) KNNIndex |
| **Embeddings** | OpenAI `text-embedding-3-small` |
| **LLM** | OpenAI `gpt-4o-mini` |
| **Containerization** | Docker |
| **Language** | Python 3.11 |

## 📁 Project Structure

```
├── api_manager.py           # Centralized API manager with rate limiting & caching
├── pathway_ingest.py        # Step 1: Novel ingestion and indexing
├── step2_extract_claims.py  # Step 2: LLM claim extraction
├── step3_retrieve_evidence.py # Step 3: Semantic retrieval
├── step4_reason_constraints.py # Step 4: LLM reasoning
├── step5_aggregate_decision.py # Step 5: Decision aggregation
├── step6_final_output.py    # Step 6: Submission formatting
├── main_pipeline.py         # Main orchestrator script
├── create_all_chunks.py     # Utility to chunk novels
├── enriched_chunks.json     # Pre-chunked novel data
├── Dockerfile               # Docker config for Step 1
├── requirements.txt         # Python dependencies
├── dataset/
│   ├── train (1).csv        # Training data with labels
│   ├── test (1).csv         # Test data for submission
│   └── books/
│       ├── The Count of Monte Cristo.txt
│       └── In search of the castaways.txt
└── outputs/                 # Generated outputs (gitignored)
    ├── claims_*.json
    ├── evidence_*.json
    ├── signals_*.json
    ├── decisions_*.json
    ├── submission.csv       # Final submission
    └── submission_with_rationale.json
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Docker
- OpenAI API key

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/kush252/CanonCheck.git
   cd CanonCheck
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   .\venv\Scripts\activate  # Windows
   # source venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   # Create .env file
   echo "OPENAI_API_KEY=your-api-key-here" > .env
   ```

5. **Create chunks for all novels** (if not already done)
   ```bash
   python create_all_chunks.py
   ```

### Running the Pipeline

#### Step 1: Embed Novel Chunks (Docker)

```bash
docker build -t pathway-step1 .
docker run --env-file .env -v "${PWD}:/app" pathway-step1
```

This creates `embeddings_cache.json` with all novel chunk embeddings.

#### Steps 2-6: Run Main Pipeline

```bash
# Train mode (with evaluation)
python main_pipeline.py --mode train

# Test mode (creates submission)
python main_pipeline.py --mode test

# Full pipeline
python main_pipeline.py --mode both
```

### Options

| Flag | Description |
|------|-------------|
| `--mode train` | Process training data with ground truth evaluation |
| `--mode test` | Process test data and create submission.csv |
| `--mode both` | Run both train and test |
| `--clear-cache` | Delete cached outputs and recompute |

## 🔒 Safety Features

The pipeline includes extensive safeguards against API overuse:

| Feature | Description |
|---------|-------------|
| **Request Limits** | Hard caps per step (e.g., 600 embeddings, 1000 LLM calls) |
| **Rate Limiting** | 0.2-0.3s delay between API calls |
| **Response Caching** | All LLM responses cached to `cache_llm_responses.json` |
| **Embedding Caching** | All embeddings cached to `embeddings_cache.json` |
| **Auto-save** | Caches save on exit or error |
| **Cost Tracking** | Estimates API cost after each run |

### API Limits

| Step | Limit | Purpose |
|------|-------|---------|
| Embeddings | 600 | Novel chunks |
| Step 2 | 100 | Claim extraction |
| Step 3 | 200 | Query expansion (disabled by default) |
| Step 4 | 1000 | Passage evaluation |
| Step 6 | 100 | Rationale generation |

## 💰 Cost Estimate

For the full pipeline (80 train + 60 test rows):

| Component | Estimated Cost |
|-----------|---------------|
| Embeddings | ~$0.01 |
| LLM Calls | ~$0.10 |
| **Total** | **~$0.11** |

## 🔧 Configuration

Key parameters can be tuned in the respective files:

### `step5_aggregate_decision.py`
```python
HARD_VIOLATION_THRESHOLD = 0.3  # Auto-contradict threshold
GLOBAL_CONFLICT_THRESHOLD = 0.05  # Overall conflict threshold
```

### `step3_retrieve_evidence.py`
```python
TOP_K_PER_QUERY = 5  # Passages per claim
MAX_EVIDENCE_PER_CLAIM = 8  # After deduplication
USE_QUERY_EXPANSION = False  # Enable for better recall (more API calls)
```

## 📝 License

MIT License

## 👥 Authors

- Kush - [@kush252](https://github.com/kush252)

---

Built for the **Kharagpur Data Science Hackathon** 🏆
