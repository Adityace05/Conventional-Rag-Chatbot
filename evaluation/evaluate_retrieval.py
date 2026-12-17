import json
import logging
import re
import sys

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
# 2. CONFIGURATION VALIDATION
# ============================================================


def validate_configuration():
    """Validate retrieval evaluation configuration."""

    if not K_VALUES:
        raise ValueError("K_VALUES cannot be empty.")

    if any(not isinstance(k, int) or isinstance(k, bool) or k <= 0 for k in K_VALUES):
        raise ValueError("All K values must be positive integers.")

    if len(K_VALUES) != len(set(K_VALUES)):
        raise ValueError("K_VALUES cannot contain duplicates.")

    if RETRIEVAL_CANDIDATES < max(K_VALUES):
        raise ValueError(
            "RETRIEVAL_CANDIDATES must be greater than or equal "
            "to the largest K value."
        )

    if RRF_K <= 0:
        raise ValueError("RRF_K must be positive.")

    if SEMANTIC_WEIGHT < 0 or BM25_WEIGHT < 0:
        raise ValueError("RRF weights cannot be negative.")

    if not 0 <= SEMANTIC_WEIGHT <= 1:
        raise ValueError("SEMANTIC_WEIGHT must be between 0 and 1.")

    if not 0 <= BM25_WEIGHT <= 1:
        raise ValueError("BM25_WEIGHT must be between 0 and 1.")

    if abs(SEMANTIC_WEIGHT + BM25_WEIGHT - 1.0) > 1e-9:
        raise ValueError("Semantic and BM25 weights must sum to 1.")

    if not STRATEGIES:
        raise ValueError("At least one retrieval strategy is required.")


# ============================================================
# 3. DATASET VALIDATION
# ============================================================


def load_dataset() -> Dict[str, Any]:
    """Load and validate the retrieval evaluation dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {DATASET_PATH}")

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise ValueError("Dataset must contain a JSON object.")

    questions = dataset.get("questions")

    if not isinstance(questions, list) or not questions:
        raise ValueError("Dataset must contain a non-empty questions list.")

    file_id = dataset.get("file_id")

    if isinstance(file_id, bool):
        raise ValueError("Dataset file_id must be an integer.")

    try:
        file_id = int(file_id)
    except (TypeError, ValueError):
        raise ValueError("Dataset file_id must be an integer.")

    if file_id <= 0:
        raise ValueError("Dataset file_id must be positive.")

    dataset["file_id"] = file_id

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

        normalized_ids = []

        for chunk_id in relevant_ids:

            if isinstance(chunk_id, bool):
                raise ValueError(f"Invalid chunk ID for question: {question_id}")

            try:
                normalized_id = int(chunk_id)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid chunk ID for question: {question_id}")

            if normalized_id < 0:
                raise ValueError(f"Chunk IDs cannot be negative: {question_id}")

            normalized_ids.append(normalized_id)

        if len(normalized_ids) != len(set(normalized_ids)):
            raise ValueError(f"Duplicate relevant chunk IDs: {question_id}")

        question["relevant_chunk_ids"] = normalized_ids

    dataset.setdefault(
        "dataset_name",
        "RAG Retrieval Evaluation",
    )

    return dataset


# ============================================================
# 4. DOCUMENT UTILITIES
# ============================================================


def get_chunk_id(document) -> Optional[int]:
    """Extract the chunk index from document metadata."""

    metadata = document.metadata or {}

    chunk_id = metadata.get("chunk_index")

    if chunk_id is None:
        return None

    if isinstance(chunk_id, bool):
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
    """Return relevant chunk IDs for an evaluation question."""

    return set(question_data["relevant_chunk_ids"])


def get_document_key(document) -> Tuple:
    """
    Generate a stable identifier for a document chunk.

    file_id and chunk_index identify the chunk.
    Additional metadata provides a fallback for incomplete records.
    """

    metadata = document.metadata or {}

    file_id = metadata.get("file_id")
    chunk_index = metadata.get("chunk_index")

    return (
        str(file_id) if file_id is not None else None,
        str(chunk_index) if chunk_index is not None else None,
        metadata.get("source"),
        metadata.get("page"),
    )


def get_ranked_chunk_ids(
    documents: List,
    expected_file_id: int,
) -> List[int]:
    """
    Extract ranked chunk IDs.

    Excludes chunks belonging to other documents and removes
    duplicates while preserving retrieval order.
    """

    ranked_ids = []
    seen_ids = set()

    for document in documents:

        metadata = document.metadata or {}

        actual_file_id = metadata.get("file_id")

        if actual_file_id is None:
            logger.warning("Skipping chunk without file_id metadata.")
            continue

        try:
            actual_file_id = int(actual_file_id)
        except (TypeError, ValueError):
            logger.warning(
                "Skipping chunk with invalid file_id: %s",
                actual_file_id,
            )
            continue

        if actual_file_id != expected_file_id:
            logger.warning(
                "Skipping chunk from unexpected file_id: %s",
                actual_file_id,
            )
            continue

        chunk_id = get_chunk_id(document)

        if chunk_id is None:
            continue

        if chunk_id in seen_ids:
            continue

        seen_ids.add(chunk_id)
        ranked_ids.append(chunk_id)

    return ranked_ids


# ============================================================
# 5. SEMANTIC SEARCH
# ============================================================


def validate_top_n(top_n: int):
    """Validate the number of retrieval candidates."""

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")


def semantic_search(
    db,
    question: str,
    top_n: int = RETRIEVAL_CANDIDATES,
    metadata_filter: Optional[dict] = None,
) -> List:
    """Retrieve documents using vector similarity."""

    validate_top_n(top_n)

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    search_kwargs = {"k": top_n}

    if metadata_filter:
        search_kwargs["filter"] = metadata_filter

    return db.similarity_search(
        question,
        **search_kwargs,
    )


# ============================================================
# 6. BM25 KEYWORD SEARCH
# ============================================================


def tokenize_text(text: str) -> List[str]:
    """Tokenize text for BM25 keyword retrieval."""

    return re.findall(
        r"\b[a-zA-Z0-9_]+\b",
        text.lower(),
    )


def keyword_search(
    db,
    question: str,
    top_n: int = RETRIEVAL_CANDIDATES,
    metadata_filter: Optional[dict] = None,
) -> List:
    """Retrieve documents using BM25 keyword matching."""

    validate_top_n(top_n)

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    from langchain_core.documents import Document
    from rank_bm25 import BM25Okapi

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

    if len(documents) != len(metadatas):
        raise RuntimeError("ChromaDB returned mismatched documents and metadata.")

    if not documents:
        return []

    query_tokens = tokenize_text(question)

    if not query_tokens:
        return []

    tokenized_corpus = [tokenize_text(document or "") for document in documents]

    valid_indices = [index for index, tokens in enumerate(tokenized_corpus) if tokens]

    if not valid_indices:
        return []

    filtered_corpus = [tokenized_corpus[index] for index in valid_indices]

    bm25 = BM25Okapi(filtered_corpus)

    scores = bm25.get_scores(query_tokens)

    # Python's sorting is stable, so equal scores retain
    # their original ChromaDB collection order.
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )

    results = []

    for ranked_index in ranked_indices:

        if len(results) >= top_n:
            break

        if scores[ranked_index] <= 0:
            continue

        original_index = valid_indices[ranked_index]

        results.append(
            Document(
                page_content=documents[original_index],
                metadata=metadatas[original_index] or {},
            )
        )

    return results


# ============================================================
# 7. HYBRID SEARCH WITH RECIPROCAL RANK FUSION
# ============================================================


def hybrid_search(
    db,
    question: str,
    top_n: int = RETRIEVAL_CANDIDATES,
    metadata_filter: Optional[dict] = None,
) -> List:
    """
    Combine semantic and BM25 retrieval using
    weighted Reciprocal Rank Fusion.
    """

    validate_top_n(top_n)

    semantic_results = semantic_search(
        db=db,
        question=question,
        top_n=top_n,
        metadata_filter=metadata_filter,
    )

    keyword_results = keyword_search(
        db=db,
        question=question,
        top_n=top_n,
        metadata_filter=metadata_filter,
    )

    semantic_rank = {}
    keyword_rank = {}
    document_map = {}

    for rank, document in enumerate(
        semantic_results,
        start=1,
    ):

        key = get_document_key(document)

        if key not in semantic_rank:
            semantic_rank[key] = rank

        document_map.setdefault(key, document)

    for rank, document in enumerate(
        keyword_results,
        start=1,
    ):

        key = get_document_key(document)

        if key not in keyword_rank:
            keyword_rank[key] = rank

        document_map.setdefault(key, document)

    # Preserve insertion order instead of using a set.
    # This makes equal-score ranking deterministic.
    all_keys = list(
        dict.fromkeys(list(semantic_rank.keys()) + list(keyword_rank.keys()))
    )

    fused_scores = {}

    for key in all_keys:

        score = 0.0

        if key in semantic_rank:
            score += SEMANTIC_WEIGHT / (RRF_K + semantic_rank[key])

        if key in keyword_rank:
            score += BM25_WEIGHT / (RRF_K + keyword_rank[key])

        fused_scores[key] = score

    ranked_keys = sorted(
        all_keys,
        key=lambda key: fused_scores[key],
        reverse=True,
    )

    return [document_map[key] for key in ranked_keys[:top_n]]


# ============================================================
# 8. RETRIEVAL STRATEGIES
# ============================================================


def retrieve_documents(
    db,
    question: str,
    strategy: str,
    top_n: int = RETRIEVAL_CANDIDATES,
    metadata_filter: Optional[dict] = None,
) -> List:
    """Execute the selected retrieval strategy."""

    validate_top_n(top_n)

    if strategy == "similarity":

        return semantic_search(
            db=db,
            question=question,
            top_n=top_n,
            metadata_filter=metadata_filter,
        )

    if strategy == "hybrid":

        return hybrid_search(
            db=db,
            question=question,
            top_n=top_n,
            metadata_filter=metadata_filter,
        )

    if strategy == "hybrid_rerank":

        candidates = hybrid_search(
            db=db,
            question=question,
            top_n=top_n,
            metadata_filter=metadata_filter,
        )

        if not candidates:
            return []

        # Import only when reranking is requested.
        from api.reranker import rerank_documents

        return rerank_documents(
            query=question,
            documents=candidates,
            top_n=top_n,
            top_k=top_n,
        )

    raise ValueError(f"Unsupported retrieval strategy: {strategy}")


# ============================================================
# 9. EVALUATION METRICS
# ============================================================


def calculate_metrics(
    retrieved_ids: List[int],
    relevant_ids: Set[int],
    k: int,
) -> Dict[str, float]:
    """
    Calculate Precision@K, Recall@K, MRR@K and Hit Rate@K.

    Precision@K = Relevant retrieved chunks / K

    Recall@K = Relevant retrieved chunks / Total relevant chunks

    MRR@K = Reciprocal rank of the first relevant result

    Hit Rate@K = 1 if at least one relevant result is retrieved
    """

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    if not isinstance(retrieved_ids, list):
        raise TypeError("retrieved_ids must be a list.")

    if not isinstance(relevant_ids, set) or not relevant_ids:
        raise ValueError("relevant_ids must be a non-empty set.")

    # Remove duplicate retrieved IDs while preserving ranking.
    unique_retrieved_ids = list(dict.fromkeys(retrieved_ids))

    retrieved_at_k = unique_retrieved_ids[:k]

    relevant_retrieved = [
        chunk_id for chunk_id in retrieved_at_k if chunk_id in relevant_ids
    ]

    # Precision@K
    precision = len(relevant_retrieved) / k

    # Recall@K
    recall = len(set(relevant_retrieved)) / len(relevant_ids)

    # MRR@K
    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(
        retrieved_at_k,
        start=1,
    ):

        if chunk_id in relevant_ids:
            reciprocal_rank = 1.0 / rank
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
# 10. EVALUATE ONE STRATEGY
# ============================================================


def evaluate_strategy(
    db,
    questions: List[Dict[str, Any]],
    strategy: str,
    file_id: int,
) -> Dict[str, Any]:
    """Evaluate one retrieval strategy across all questions."""

    metric_results = defaultdict(list)
    question_results = []

    metadata_filter = {
        "file_id": file_id,
    }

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

        retrieved_ids = get_ranked_chunk_ids(
            documents=retrieved_documents,
            expected_file_id=file_id,
        )

        individual_metrics = {}

        for k in K_VALUES:

            metrics = calculate_metrics(
                retrieved_ids=retrieved_ids,
                relevant_ids=relevant_ids,
                k=k,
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
                "retrieved_count": len(retrieved_ids),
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
# 11. PRINT COMPARISON
# ============================================================


def print_comparison(
    all_results: Dict[str, Any],
):
    """Print a comparison table for retrieval strategies."""

    metric_names = [
        f"{metric}@{k}"
        for k in K_VALUES
        for metric in [
            "precision",
            "recall",
            "mrr",
            "hit_rate",
        ]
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
# 12. SAVE RESULTS
# ============================================================


def save_results(
    output: Dict[str, Any],
):
    """Save evaluation results using an atomic file replacement."""

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = RESULTS_PATH.with_suffix(".tmp")

    try:

        with temporary_path.open(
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

    except Exception:

        temporary_path.unlink(missing_ok=True)

        raise

    print(f"\nDetailed results saved to: {RESULTS_PATH}")


# ============================================================
# 13. MAIN
# ============================================================


def main():

    print("=" * 65)
    print("RAG RETRIEVAL EVALUATION")
    print("=" * 65)

    validate_configuration()

    # Validate the dataset before initializing external services.
    dataset = load_dataset()

    questions = dataset["questions"]
    file_id = dataset["file_id"]

    print(f"\nDataset: {dataset['dataset_name']}")
    print(f"Total questions: {len(questions)}")
    print(f"Evaluating document File ID: {file_id}")

    # Load ChromaDB only after configuration and dataset validation.
    from api.chroma_utils import vectorstore

    all_results = {}

    for strategy in STRATEGIES:

        logger.info(
            "Starting evaluation for strategy: %s",
            strategy,
        )

        try:

            all_results[strategy] = evaluate_strategy(
                db=vectorstore,
                questions=questions,
                strategy=strategy,
                file_id=file_id,
            )

        except Exception:

            logger.exception(
                "Evaluation failed for strategy: %s",
                strategy,
            )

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
            "rrf_k": RRF_K,
            "semantic_weight": SEMANTIC_WEIGHT,
            "bm25_weight": BM25_WEIGHT,
        },
        "strategies": all_results,
    }

    save_results(output)


# ============================================================
# 14. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    main()
