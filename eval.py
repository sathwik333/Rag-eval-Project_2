import os
import json
from dotenv import load_dotenv
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from datasets import Dataset, load_dataset
from retreival import load_vector_store, retrieve, generate
from reranker import load_reranker, ask_with_rerank

load_dotenv()

NUM_EVAL_QUESTIONS = 20


def load_hotpotqa_eval(num_questions=NUM_EVAL_QUESTIONS):
    print(f"Loading {num_questions} eval questions from HotpotQA train split...")
    dataset = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split="train")
    eval_items = []
    for item in dataset.select(range(80, 100)):
        eval_items.append({
            "question": item["question"],
            "ground_truth": item["answer"]
        })
    print(f"Loaded {len(eval_items)} eval questions")
    return eval_items


def run_rag_on_dataset(vectorstore, eval_items):
    print(f"\nRunning RAG on {len(eval_items)} questions...")
    eval_rows = []
    for i, item in enumerate(eval_items):
        question = item["question"]
        chunks = retrieve(vectorstore=vectorstore, question=question)
        result = generate(question=question,chunks= chunks)
        eval_rows.append({
            "question": question,
            "answer": result["answer"],
            "contexts": [c["text"] for c in chunks],
            "ground_truth": item["ground_truth"]
        })
        print(f"  {i+1}/{len(eval_items)}: {question[:50]}")
    return eval_rows


def run_rag_on_dataset_with_rerank(eval_items):
    print(f"\nRunning RAG with reranking on {len(eval_items)} questions...")
    reranker = load_reranker()
    eval_rows = []
    for i, item in enumerate(eval_items):
        question = item["question"]
        result = ask_with_rerank(question, reranker=reranker)
        eval_rows.append({
            "question": question,
            "answer": result["answer"],
            "contexts": [s["text"] for s in result["sources"]],
            "ground_truth": item["ground_truth"]
        })
        print(f"  {i+1}/{len(eval_items)}: {question[:50]}")
    return eval_rows


def score_with_ragas(eval_rows):
    print("\nScoring with RAGAS...")
    dataset = Dataset.from_list(eval_rows)
    results = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ]
    )
    return results


def print_comparison(baseline_scores, rerank_scores):
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    print(f"\n{'Metric':<25} {'Baseline':>10} {'Reranked':>10} {'Delta':>10}")
    print("-" * 55)
    for m in metrics:
        base = baseline_scores[m]
        reranked = rerank_scores[m]
        delta = reranked - base
        arrow = "↑" if delta > 0 else "↓"
        print(f"{m:<25} {base:>10.4f} {reranked:>10.4f} {arrow}{abs(delta):>8.4f}")


def run_eval():
    vectorstore = load_vector_store()
    eval_items = load_hotpotqa_eval()

    # baseline
    print("\n=== Baseline (no reranking) ===")
    eval_rows = run_rag_on_dataset(vectorstore=vectorstore, eval_items=eval_items)
    baseline_scores = score_with_ragas(eval_rows)

    # with reranking
    print("\n=== With Reranking ===")
    rerank_rows = run_rag_on_dataset_with_rerank(eval_items)
    rerank_scores = score_with_ragas(rerank_rows)

    # comparison
    print("\n--- Score Comparison ---")
    print_comparison(baseline_scores, rerank_scores)

    # save combined results
    combined = {
        "baseline": {
            "faithfulness": round(baseline_scores["faithfulness"], 4),
            "answer_relevancy": round(baseline_scores["answer_relevancy"], 4),
            "context_precision": round(baseline_scores["context_precision"], 4),
            "context_recall": round(baseline_scores["context_recall"], 4),
        },
        "reranked": {
            "faithfulness": round(rerank_scores["faithfulness"], 4),
            "answer_relevancy": round(rerank_scores["answer_relevancy"], 4),
            "context_precision": round(rerank_scores["context_precision"], 4),
            "context_recall": round(rerank_scores["context_recall"], 4),
        }
    }
    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
    print("\nResults saved to eval_results.json")


if __name__ == "__main__":
    run_eval()