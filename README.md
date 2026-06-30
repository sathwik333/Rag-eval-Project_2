# Production RAG with RAGAS Evaluation — HotpotQA

A production-grade Retrieval Augmented Generation (RAG) pipeline built over the HotpotQA dataset with automated evaluation using RAGAS metrics, exposed as a REST API. The project focuses on measurable retrieval quality — not just building a RAG system, but proving it works, experimenting with improvements, and being honest about what helped and what didn't.

## What makes this different

Most RAG projects stop at "it returns an answer." This project measures *how good* the answers are across four RAGAS metrics, compares retrieval configurations, and tests a reranking stage — reporting results even when they don't improve performance.

## Tech Stack

Python · LangChain · OpenAI GPT-4o-mini · ChromaDB · HuggingFace sentence-transformers · flashrank (cross-encoder reranking) · RAGAS · FastAPI · HotpotQA

## Architecture

HotpotQA Dataset

↓

ingest.py — chunk articles → embed with all-MiniLM-L6-v2 → store in ChromaDB

↓

rag.py — embed question → similarity search → generate answer with citations

↓

reranker.py — cross-encoder reranking stage (optional, experimental)

↓

eval.py — run HotpotQA questions → score with RAGAS → compare configs

↓

main.py — FastAPI REST service wrapping the pipeline

## RAGAS Metrics Explained

| Metric | What it measures |
|---|---|
| Faithfulness | Are answer claims supported by retrieved context? (hallucination check) |
| Answer Relevancy | Does the answer actually address the question? |
| Context Precision | Are retrieved chunks relevant to the question? |
| Context Recall | Did retrieval find all facts needed to answer? |

## Experiment 1 — Retrieval Configuration Comparison

Three configurations were tested to find the optimal balance across all four metrics:

| Config | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---|---|---|---|
| TOP_K=4, chunk=500 | 0.6967 | 0.7701 | 0.6917 | 0.6150 |
| TOP_K=6, chunk=500 | 0.7300 | 0.8119 | 0.6663 | 0.7333 |
| TOP_K=6, chunk=300 | 0.7650 | 0.8202 | 0.6269 | 0.7083 |

**Best config: TOP_K=6, chunk=500** — best balance across all metrics. Highest context recall (0.7333) with acceptable precision (0.6663). This is the configuration used in production.

### Key findings

- Increasing TOP_K from 4 to 6 improved context recall by **+11.8%** — more chunks retrieved means more supporting facts found
- Smaller chunk size (300) improved faithfulness by **+3.5%** — focused chunks reduce hallucination
- Classic precision-recall tradeoff observed — higher TOP_K improves recall but introduces retrieval noise, reducing precision

## Experiment 2 — Cross-Encoder Reranking

Added a second-stage cross-encoder (`ms-marco-MiniLM-L-12-v2` via flashrank) to rerank the top 6 retrieved chunks down to the top 3 before generation.

| Metric | Baseline (no rerank) | Reranked | Delta |
|---|---|---|---|
| Faithfulness | 0.7317 | 0.6983 | -0.033 |
| Answer Relevancy | 0.7285 | 0.6455 | -0.083 |
| Context Precision | 0.6858 | 0.6917 | +0.006 |
| Context Recall | 0.8000 | 0.8000 | 0.000 |

**Finding: reranking did not improve this pipeline.** Baseline retrieval was already reasonably precise (0.6858), so cutting from 6 chunks to 3 removed some useful context along with noise, slightly hurting answer relevancy. Context precision barely moved, meaning the reranker wasn't filtering much real noise out — there wasn't enough of it to remove.

**Conclusion:** reranking helps most when the initial candidate pool is large (10-20 chunks) and noisy. With a small, already-decent candidate pool of 6, the reranking step traded away useful context for a precision gain too small to be worth it. Production uses the baseline (no reranking) configuration based on this evidence.

## Project Structure

├── ingest.py            # load HotpotQA → chunk → embed → store in ChromaDB

├── rag.py               # retriever + generator with source citations

├── reranker.py          # cross-encoder reranking stage (experimental)

├── eval.py              # RAGAS evaluation harness with config + rerank comparison

├── main.py              # FastAPI REST service

├── eval_results.json    # detailed scores for all experiments

├── requirements.txt

└── README.md

## Setup

### 1. Clone the repo

```powershell
git clone https://github.com/sathwik333/rag-eval-project.git
cd rag-eval-project
```

### 2. Create virtual environment with Python 3.11

```powershell
uv python install 3.11
uv venv --python 3.11 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

### 3. Add your OpenAI API key

Create a `.env` file:

OPENAI_API_KEY=your_key_here

### 4. Ingest the dataset

```powershell
python ingest.py
```

Downloads HotpotQA from HuggingFace, extracts Wikipedia articles, chunks them, embeds with all-MiniLM-L6-v2, and stores in ChromaDB.

## Run the API

```powershell
python -m uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs for the interactive API UI.

### POST /ask

**Request:**
```json
{
  "question": "Where is 101 Park Avenue located?"
}
```

**Response:**
```json
{
  "question": "Where is 101 Park Avenue located?",
  "answer": "101 Park Avenue is located in New York City.",
  "sources": [
    {
      "source": "101_Park_Avenue",
      "chunk_index": 0,
      "retrieval_score": 0.42,
      "rerank_score": 0.91
    }
  ]
}
```

### GET /health

```json
{
  "status": "ok",
  "vectorstore_ready": true,
  "reranker_ready": true
}
```

## Run evaluation

```powershell
python eval.py
```

Runs both the baseline and reranked pipelines against HotpotQA questions, prints a side-by-side comparison, and saves results to `eval_results.json`.

## Key Design Decisions

**Why all-MiniLM-L6-v2 for embeddings?**
Free, runs locally, no API costs. The same model must be used at ingest and retrieval time — different models produce incompatible vector spaces.

**Why HotpotQA?**
Multi-hop questions require reasoning across two documents, making retrieval genuinely hard. Ground truth answers are human-verified, so RAGAS context recall scores are meaningful benchmarks.

**Why report a reranking experiment that didn't help?**
Honest evaluation is more valuable than cherry-picked results. The experiment confirms reranking is configuration-dependent — it helps with large, noisy candidate pools, not small precise ones. Knowing when *not* to use a technique is as important as knowing how to use it.


## Next Improvements

- Re-test reranking with a larger candidate pool (TOP_K_RETRIEVE=10-15) to see if it performs better with more noise to filter
- Implement hybrid BM25 + dense retrieval for better exact-match queries
- Increase eval set from 20 to 100 questions for more statistically reliable scores
- Add retrieval sufficiency checking to skip generation when no relevant chunks are found

## Author

Sathwik Vajinapally
