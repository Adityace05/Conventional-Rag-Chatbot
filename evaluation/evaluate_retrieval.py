import json
import sys
import traceback
from pathlib import Path
from collections import defaultdict

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from api.chroma_utils import vectorstore
from api.reranker import rerank_documents
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

DATASET_PATH = PROJECT_ROOT / "evaluation" / "dataset.json"
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results.json"

K_VALUES = [1, 3, 5]
RETRIEVAL_CANDIDATES = 20

RRF_K = 60
SEMANTIC_WEIGHT = 0.5
BM25_WEIGHT = 0.5

STRATEGIES = ["similarity", "hybrid", "hybrid_rerank"]


# --------------------------------------------------
# DATASET
# --------------------------------------------------


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {DATASET_PATH}")

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not dataset.get("questions"):
        raise ValueError("Evaluation dataset contains no questions.")

    for question in dataset["questions"]:
        if not question.get("question"):
            raise ValueError(f"Missing question text: {question}")

        if not question.get("relevant_chunk_ids"):
            raise ValueError(f"Missing relevant_chunk_ids: {question.get('id')}")

    return dataset


# --------------------------------------------------
# DOCUMENT UTILITIES
# --------------------------------------------------


def get_chunk_id(document):
    chunk_id = document.metadata.get("chunk_index")

    if chunk_id is None:
        return None

    return int(chunk_id)


def get_relevant_ids(question_data):
    return {int(chunk_id) for chunk_id in question_data["relevant_chunk_ids"]}


def get_document_key(document):
    metadata = document.metadata

    return (
        metadata.get("file_id"),
        metadata.get("chunk_index"),
        metadata.get("source"),
        metadata.get("page"),
    )


# --------------------------------------------------
# SEMANTIC SEARCH
# --------------------------------------------------


def semantic_search(db, question, top_n=20, metadata_filter=None):
    search_kwargs = {"k": top_n}

    if metadata_filter:
        search_kwargs["filter"] = metadata_filter

    return db.similarity_search(question, **search_kwargs)


# --------------------------------------------------
# BM25 SEARCH
# --------------------------------------------------


def keyword_search(db, question, top_n=20, metadata_filter=None):

    get_kwargs = {"include": ["documents", "metadatas"]}

    if metadata_filter:
        get_kwargs["where"] = metadata_filter

    collection_data = db.get(**get_kwargs)

    documents = collection_data.get("documents") or []
    metadatas = collection_data.get("metadatas") or []

    if not documents:
        return []

    tokenized_corpus = [document.lower().split() for document in documents]

    bm25 = BM25Okapi(tokenized_corpus)

    query_tokens = question.lower().split()

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)), key=lambda index: scores[index], reverse=True
    )[:top_n]

    results = []

    for index in ranked_indices:

        if scores[index] <= 0:
            continue

        results.append(
            Document(page_content=documents[index], metadata=metadatas[index] or {})
        )

    return results


# --------------------------------------------------
# HYBRID SEARCH WITH RRF
# --------------------------------------------------


def hybrid_search(db, question, top_n=20, metadata_filter=None):

    semantic_results = semantic_search(db, question, top_n, metadata_filter)

    keyword_results = keyword_search(db, question, top_n, metadata_filter)

    semantic_rank = {}
    keyword_rank = {}
    document_map = {}

    for rank, document in enumerate(semantic_results, start=1):

        key = get_document_key(document)

        semantic_rank[key] = rank
        document_map[key] = document

    for rank, document in enumerate(keyword_results, start=1):

        key = get_document_key(document)

        keyword_rank[key] = rank
        document_map[key] = document

    all_keys = set(semantic_rank) | set(keyword_rank)

    fused_scores = {}

    for key in all_keys:

        score = 0.0

        if key in semantic_rank:
            score += SEMANTIC_WEIGHT / (RRF_K + semantic_rank[key])

        if key in keyword_rank:
            score += BM25_WEIGHT / (RRF_K + keyword_rank[key])

        fused_scores[key] = score

    ranked_keys = sorted(fused_scores, key=fused_scores.get, reverse=True)

    return [document_map[key] for key in ranked_keys[:top_n]]


# --------------------------------------------------
# RETRIEVAL STRATEGIES
# --------------------------------------------------


def retrieve_documents(db, question, strategy, top_n=20, metadata_filter=None):

    if strategy == "similarity":

        return semantic_search(db, question, top_n, metadata_filter)

    if strategy == "hybrid":

        return hybrid_search(db, question, top_n, metadata_filter)

    if strategy == "hybrid_rerank":

        candidates = hybrid_search(db, question, top_n, metadata_filter)

        return rerank_documents(question, candidates, top_n=top_n, top_k=top_n)

    raise ValueError(f"Unsupported retrieval strategy: {strategy}")


# --------------------------------------------------
# EVALUATION METRICS
# --------------------------------------------------


def calculate_metrics(retrieved_ids, relevant_ids, k):

    retrieved_at_k = retrieved_ids[:k]

    relevant_retrieved = [
        chunk_id for chunk_id in retrieved_at_k if chunk_id in relevant_ids
    ]

    # Precision@K
    precision = len(relevant_retrieved) / k if k > 0 else 0

    # Recall@K
    recall = len(set(relevant_retrieved)) / len(relevant_ids) if relevant_ids else 0

    # MRR@K
    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(retrieved_at_k, start=1):
        if chunk_id in relevant_ids:
            reciprocal_rank = 1 / rank
            break

    # Hit Rate@K
    hit_rate = 1.0 if relevant_retrieved else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "hit_rate": hit_rate,
    }


# --------------------------------------------------
# EVALUATE ONE STRATEGY
# --------------------------------------------------


def evaluate_strategy(db, questions, strategy, metadata_filter=None):

    metric_results = defaultdict(list)
    question_results = []

    print(f"\nEvaluating: {strategy}")
    print("-" * 65)

    for question_data in questions:

        question_id = question_data["id"]
        question = question_data["question"]

        relevant_ids = get_relevant_ids(question_data)

        retrieved_documents = retrieve_documents(
            db,
            question,
            strategy,
            top_n=RETRIEVAL_CANDIDATES,
            metadata_filter=metadata_filter,
        )

        retrieved_ids = [
            get_chunk_id(document)
            for document in retrieved_documents
            if get_chunk_id(document) is not None
        ]

        # Prevent duplicate chunk IDs from inflating metrics.
        retrieved_ids = list(dict.fromkeys(retrieved_ids))

        individual_metrics = {}

        for k in K_VALUES:

            metrics = calculate_metrics(retrieved_ids, relevant_ids, k)

            individual_metrics[f"@{k}"] = metrics

            for metric, value in metrics.items():
                metric_results[f"{metric}@{k}"].append(value)

        question_results.append(
            {
                "question_id": question_id,
                "question": question,
                "relevant_chunk_ids": sorted(relevant_ids),
                "retrieved_chunk_ids": retrieved_ids,
                "metrics": individual_metrics,
            }
        )

        print(
            f"{question_id}: "
            f"Retrieved={len(retrieved_ids)}, "
            f"Relevant={len(relevant_ids)}"
        )

    average_metrics = {}

    for metric, values in metric_results.items():

        average_metrics[metric] = sum(values) / len(values) if values else 0.0

    return {"average_metrics": average_metrics, "question_results": question_results}


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------


def print_comparison(all_results):

    metric_names = [
        "precision@1",
        "recall@1",
        "mrr@1",
        "hit_rate@1",
        "precision@3",
        "recall@3",
        "mrr@3",
        "hit_rate@3",
        "precision@5",
        "recall@5",
        "mrr@5",
        "hit_rate@5",
    ]

    print("\n")
    print("=" * 100)
    print("RETRIEVAL EVALUATION COMPARISON")
    print("=" * 100)

    header = f"{'Metric':<18}"

    for strategy in all_results:
        header += f"{strategy:<25}"

    print(header)
    print("-" * 100)

    for metric in metric_names:

        row = f"{metric:<18}"

        for strategy in all_results:

            value = all_results[strategy]["average_metrics"].get(metric, 0)

            row += f"{value:<25.4f}"

        print(row)

    print("=" * 100)


# --------------------------------------------------
# MAIN
# --------------------------------------------------


def main():

    print("=" * 65)
    print("RAG RETRIEVAL EVALUATION")
    print("=" * 65)

    dataset = load_dataset()

    questions = dataset["questions"]

    print(f"\nDataset: {dataset['dataset_name']}")
    print(f"Total questions: {len(questions)}")

    # Use the document filter when a file_id is specified.
    file_id = dataset.get("file_id")

    metadata_filter = {"file_id": file_id} if file_id is not None else None

    db = vectorstore

    all_results = {}

    for strategy in STRATEGIES:

        try:

            all_results[strategy] = evaluate_strategy(
                db, questions, strategy, metadata_filter
            )

        except Exception as error:

            print(f"\nERROR evaluating {strategy}: {error}")

            traceback.print_exc()

            raise

    print_comparison(all_results)

    output = {
        "dataset_name": dataset["dataset_name"],
        "total_questions": len(questions),
        "strategies": all_results,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:

        json.dump(output, file, indent=4)

    print(f"\nDetailed results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
