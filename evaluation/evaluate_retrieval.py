import json
import logging
import sys
import traceback

from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Set, Any

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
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

STRATEGIES = [
    "similarity",
    "hybrid",
    "hybrid_rerank",
]

logger = logging.getLogger(__name__)


# ============================================================
# 2. DATASET VALIDATION
# ============================================================


def load_dataset() -> Dict[str, Any]:
    """Load and validate the retrieval evaluation dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {DATASET_PATH}")

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise ValueError("Dataset must contain a JSON object.")

    questions = dataset.get("questions")

    if not isinstance(questions, list) or not questions:
        raise ValueError("Dataset must contain a non-empty questions list.")

    question_ids = set()

    for index, question in enumerate(questions):

        if not isinstance(question, dict):
            raise ValueError(f"Question at index {index} must be an object.")

        question_id = question.get("id")
        question_text = question.get("question")
        relevant_ids = question.get("relevant_chunk_ids")

        if question_id is None:
            raise ValueError(f"Missing question ID at index {index}.")

        if question_id in question_ids:
            raise ValueError(f"Duplicate question ID: {question_id}")

        question_ids.add(question_id)

        if not isinstance(question_text, str) or not question_text.strip():
            raise ValueError(f"Invalid question text for ID: {question_id}")

        if not isinstance(relevant_ids, list) or not relevant_ids:
            raise ValueError(f"Missing relevant_chunk_ids for ID: {question_id}")

        try:
            normalized_ids = [int(chunk_id) for chunk_id in relevant_ids]

        except (TypeError, ValueError):
            raise ValueError(f"Invalid relevant chunk ID for question: {question_id}")

        if any(chunk_id < 0 for chunk_id in normalized_ids):
            raise ValueError(f"Chunk IDs cannot be negative: {question_id}")

        question["relevant_chunk_ids"] = list(dict.fromkeys(normalized_ids))

    dataset.setdefault("dataset_name", "RAG Retrieval Evaluation")

    return dataset


# ============================================================
# 3. DOCUMENT UTILITIES
# ============================================================


def get_chunk_id(document: Document) -> Optional[int]:
    """Extract the chunk index from document metadata."""

    chunk_id = document.metadata.get("chunk_index")

    if chunk_id is None:
        return None

    try:
        return int(chunk_id)

    except (TypeError, ValueError):
        logger.warning(
            "Invalid chunk_index metadata: %s",
            chunk_id,
        )

        return None


def get_relevant_ids(
    question_data: Dict[str, Any],
) -> Set[int]:

    return set(question_data["relevant_chunk_ids"])


def get_document_key(document: Document) -> tuple:
    """
    Generate a unique key for a document chunk.

    Including file_id prevents chunks from different documents
    with identical chunk indexes from being treated as identical.
    """

    metadata = document.metadata

    return (
        metadata.get("file_id"),
        metadata.get("chunk_index"),
        metadata.get("source"),
        metadata.get("page"),
    )


# ============================================================
# 4. SEMANTIC SEARCH
# ============================================================


def semantic_search(
    db,
    question: str,
    top_n: int = RETRIEVAL_CANDIDATES,
    metadata_filter: Optional[dict] = None,
) -> List[Document]:

    if top_n <= 0:
        raise ValueError("top_n must be greater than zero.")

    search_kwargs = {
        "k": top_n,
    }

    if metadata_filter:
        search_kwargs["filter"] = metadata_filter

    return db.similarity_search(
        question,
        **search_kwargs,
    )


# ============================================================
# 5. BM25 KEYWORD SEARCH
# ============================================================


def keyword_search(
    db,
    question: str,
    top_n: int = RETRIEVAL_CANDIDATES,
    metadata_filter: Optional[dict] = None,
) -> List[Document]:

    if top_n <= 0:
        raise ValueError("top_n must be greater than zero.")

    get_kwargs = {
        "include": [
            "documents",
            "metadatas",
        ]
    }

    if metadata_filter:
        get_kwargs["where"] = metadata_filter

    collection_data = db.get(**get_kwargs)

    documents = collection_data.get("documents") or []
    metadatas = collection_data.get("metadatas") or []

    if not documents:
        return []

    tokenized_corpus = [document.lower().split() for document in documents]

    # BM25 requires a non-empty corpus.
    if not any(tokenized_corpus):
        return []

    bm25 = BM25Okapi(tokenized_corpus)

    query_tokens = question.lower().split()

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )[:top_n]

    results = []

    for index in ranked_indices:

        if scores[index] <= 0:
            continue

        results.append(
            Document(
                page_content=documents[index],
                metadata=metadatas[index] or {},
            )
        )

    return results


# ============================================================
# 6. HYBRID SEARCH WITH RECIPROCAL RANK FUSION
# ============================================================


def hybrid_search(
    db,
    question: str,
    top_n: int = RETRIEVAL_CANDIDATES,
    metadata_filter: Optional[dict] = None,
) -> List[Document]:

    semantic_results = semantic_search(
        db,
        question,
        top_n,
        metadata_filter,
    )

    keyword_results = keyword_search(
        db,
        question,
        top_n,
        metadata_filter,
    )

    semantic_rank = {}
    keyword_rank = {}
    document_map = {}

    for rank, document in enumerate(
        semantic_results,
        start=1,
    ):

        key = get_document_key(document)

        semantic_rank[key] = rank
        document_map[key] = document

    for rank, document in enumerate(
        keyword_results,
        start=1,
    ):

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

    ranked_keys = sorted(
        fused_scores,
        key=lambda key: fused_scores[key],
        reverse=True,
    )

    return [document_map[key] for key in ranked_keys[:top_n]]


# ============================================================
# 7. RETRIEVAL STRATEGIES
# ============================================================


def retrieve_documents(
    db,
    question: str,
    strategy: str,
    top_n: int = RETRIEVAL_CANDIDATES,
    metadata_filter: Optional[dict] = None,
) -> List[Document]:

    if strategy == "similarity":

        return semantic_search(
            db,
            question,
            top_n,
            metadata_filter,
        )

    if strategy == "hybrid":

        return hybrid_search(
            db,
            question,
            top_n,
            metadata_filter,
        )

    if strategy == "hybrid_rerank":

        candidates = hybrid_search(
            db,
            question,
            top_n,
            metadata_filter,
        )

        if not candidates:
            return []

        return rerank_documents(
            question,
            candidates,
            top_n=top_n,
            top_k=top_n,
        )

    raise ValueError(f"Unsupported retrieval strategy: {strategy}")


# ============================================================
# 8. EVALUATION METRICS
# ============================================================


def calculate_metrics(
    retrieved_ids: List[int],
    relevant_ids: Set[int],
    k: int,
) -> Dict[str, float]:

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    retrieved_at_k = retrieved_ids[:k]

    relevant_retrieved = [
        chunk_id for chunk_id in retrieved_at_k if chunk_id in relevant_ids
    ]

    # Precision@K
    precision = len(relevant_retrieved) / k

    # Recall@K
    recall = len(set(relevant_retrieved)) / len(relevant_ids) if relevant_ids else 0.0

    # Reciprocal Rank
    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(
        retrieved_at_k,
        start=1,
    ):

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


# ============================================================
# 9. EVALUATE ONE STRATEGY
# ============================================================


def evaluate_strategy(
    db,
    questions: List[Dict[str, Any]],
    strategy: str,
    metadata_filter: Optional[dict] = None,
) -> Dict[str, Any]:

    metric_results = defaultdict(list)
    question_results = []

    print(f"\nEvaluating strategy: {strategy}")
    print("-" * 65)

    for question_data in questions:

        question_id = question_data["id"]
        question = question_data["question"]

        relevant_ids = get_relevant_ids(question_data)

        retrieved_documents = retrieve_documents(
            db=db,
            question=question,
            strategy=strategy,
            top_n=RETRIEVAL_CANDIDATES,
            metadata_filter=metadata_filter,
        )

        retrieved_ids = []

        for document in retrieved_documents:

            chunk_id = get_chunk_id(document)

            if chunk_id is not None:
                retrieved_ids.append(chunk_id)

        # Remove duplicates without changing ranking order.
        retrieved_ids = list(dict.fromkeys(retrieved_ids))

        individual_metrics = {}

        for k in K_VALUES:

            metrics = calculate_metrics(
                retrieved_ids,
                relevant_ids,
                k,
            )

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

    average_metrics = {
        metric: (sum(values) / len(values) if values else 0.0)
        for metric, values in metric_results.items()
    }

    return {
        "average_metrics": average_metrics,
        "question_results": question_results,
    }


# ============================================================
# 10. PRINT COMPARISON
# ============================================================


def print_comparison(
    all_results: Dict[str, Any],
):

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

            value = all_results[strategy]["average_metrics"].get(metric, 0.0)

            row += f"{value:<25.4f}"

        print(row)

    print("=" * 100)


# ============================================================
# 11. SAVE RESULTS
# ============================================================


def save_results(
    output: Dict[str, Any],
):
    """Save results safely using a temporary file."""

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = RESULTS_PATH.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False,
        )

    temporary_path.replace(RESULTS_PATH)

    print(f"\nDetailed results saved to: {RESULTS_PATH}")


# ============================================================
# 12. MAIN
# ============================================================


def main():

    print("=" * 65)
    print("RAG RETRIEVAL EVALUATION")
    print("=" * 65)

    dataset = load_dataset()

    questions = dataset["questions"]

    print(f"\nDataset: {dataset['dataset_name']}")

    print(f"Total questions: {len(questions)}")

    file_id = dataset.get("file_id")

    metadata_filter = {"file_id": file_id} if file_id is not None else None

    if metadata_filter is None:
        print(
            "\nWARNING: No file_id specified in dataset. "
            "Chunk indexes may overlap across documents."
        )

    else:
        print(f"Evaluating document File ID: {file_id}")

    all_results = {}

    for strategy in STRATEGIES:

        try:

            all_results[strategy] = evaluate_strategy(
                db=vectorstore,
                questions=questions,
                strategy=strategy,
                metadata_filter=metadata_filter,
            )

        except Exception as error:

            print(f"\nERROR evaluating {strategy}: {error}")

            traceback.print_exc()

            raise

    print_comparison(all_results)

    output = {
        "dataset_name": dataset["dataset_name"],
        "total_questions": len(questions),
        "evaluation_config": {
            "k_values": K_VALUES,
            "retrieval_candidates": RETRIEVAL_CANDIDATES,
            "strategies": STRATEGIES,
            "file_id": file_id,
        },
        "strategies": all_results,
    }

    save_results(output)


if __name__ == "__main__":
    main()
