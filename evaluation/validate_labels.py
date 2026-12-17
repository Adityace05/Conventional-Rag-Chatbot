import json
import logging
import sys

from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from langchain_core.documents import Document

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATASET_PATH = PROJECT_ROOT / "evaluation" / "dataset.json"

TOP_K = 5
CONTENT_LENGTH = 700

logger = logging.getLogger(__name__)


# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


# ============================================================
# 3. DATASET VALIDATION
# ============================================================


def load_dataset() -> Dict[str, Any]:
    """Load and validate the retrieval evaluation dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise ValueError("Dataset must be a JSON object.")

    file_id = dataset.get("file_id")

    if not isinstance(file_id, int) or isinstance(file_id, bool) or file_id <= 0:
        raise ValueError("Dataset must contain a positive integer file_id.")

    questions = dataset.get("questions")

    if not isinstance(questions, list) or not questions:
        raise ValueError("Dataset must contain a non-empty questions list.")

    seen_ids = set()

    for index, item in enumerate(questions):

        if not isinstance(item, dict):
            raise ValueError(f"Question at index {index} must be an object.")

        question_id = item.get("id")
        question = item.get("question")
        relevant_ids = item.get("relevant_chunk_ids")

        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(f"Invalid question ID at index {index}.")

        if question_id in seen_ids:
            raise ValueError(f"Duplicate question ID: {question_id}")

        seen_ids.add(question_id)

        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Invalid question for ID: {question_id}")

        if not isinstance(relevant_ids, list) or not relevant_ids:
            raise ValueError(f"Missing relevant chunk labels: {question_id}")

        for chunk_id in relevant_ids:

            if (
                not isinstance(chunk_id, int)
                or isinstance(chunk_id, bool)
                or chunk_id < 0
            ):
                raise ValueError(f"Invalid chunk ID for {question_id}: {chunk_id}")

        if len(relevant_ids) != len(set(relevant_ids)):
            raise ValueError(f"Duplicate relevant chunk IDs: {question_id}")

    return dataset


# ============================================================
# 4. VECTOR STORE INITIALIZATION
# ============================================================


def get_vectorstore():
    """
    Initialize the vector store only when required.

    This keeps dataset validation and metric calculations
    independent of ChromaDB and embedding model initialization.
    """

    from api.chroma_utils import vectorstore

    return vectorstore


# ============================================================
# 5. CHUNK METADATA HELPERS
# ============================================================


def get_chunk_id(
    item: Any,
) -> Optional[int]:
    """Extract chunk_index from a Document or metadata dictionary."""

    if isinstance(item, Document):
        metadata = item.metadata

    elif isinstance(item, dict):
        metadata = item

    else:
        return None

    if not isinstance(metadata, dict):
        return None

    chunk_id = metadata.get("chunk_index")

    if chunk_id is None:
        return None

    try:
        normalized_id = int(chunk_id)

    except (TypeError, ValueError):
        return None

    if normalized_id < 0:
        return None

    return normalized_id


# ============================================================
# 6. LOAD INDEXED CHUNKS
# ============================================================


def build_chunk_map(
    file_id: int,
    db=None,
) -> Dict[int, Document]:
    """
    Load all indexed chunks belonging to a document.

    Returns:
        Dictionary mapping chunk_index to LangChain Document.
    """

    if db is None:
        db = get_vectorstore()

    collection_data = db.get(
        where={
            "file_id": file_id,
        },
        include=[
            "documents",
            "metadatas",
        ],
    )

    contents = collection_data.get("documents") or []

    metadatas = collection_data.get("metadatas") or []

    if len(contents) != len(metadatas):
        raise RuntimeError("ChromaDB returned mismatched documents and metadata.")

    chunk_map = {}

    for content, metadata in zip(contents, metadatas):

        if not isinstance(content, str) or not content.strip():
            continue

        metadata = metadata or {}

        chunk_id = get_chunk_id(metadata)

        if chunk_id is None:
            logger.warning("Skipping chunk with missing or invalid chunk_index.")
            continue

        actual_file_id = metadata.get("file_id")

        if actual_file_id != file_id:
            logger.warning(
                "Skipping chunk with unexpected file_id: %s",
                actual_file_id,
            )
            continue

        if chunk_id in chunk_map:
            raise RuntimeError(
                f"Duplicate chunk_index detected: {chunk_id}. "
                "Chunk IDs must be unique within a document."
            )

        chunk_map[chunk_id] = Document(
            page_content=content,
            metadata=metadata,
        )

    return chunk_map


# ============================================================
# 7. CHUNK DISPLAY
# ============================================================


def display_chunk(
    document: Document,
    label: str = "CHUNK",
):
    """Display chunk metadata and a preview of its content."""

    metadata = document.metadata or {}

    print(f"\n[{label}]")

    print(f"Chunk ID : {metadata.get('chunk_index')}")

    print(f"Page     : {metadata.get('page')}")

    print(f"Filename : {metadata.get('source')}")

    print("-" * 75)

    content = document.page_content.strip()

    print(content[:CONTENT_LENGTH])

    if len(content) > CONTENT_LENGTH:
        print("... [truncated]")


# ============================================================
# 8. QUESTION LABEL VALIDATION
# ============================================================


def validate_question_labels(
    question_data: Dict[str, Any],
    chunk_map: Dict[int, Document],
):
    """
    Check whether assigned relevant chunks exist in ChromaDB.

    Returns:
        relevant_ids, missing_ids
    """

    relevant_ids = set(question_data["relevant_chunk_ids"])

    indexed_ids = set(chunk_map.keys())

    missing_ids = sorted(relevant_ids - indexed_ids)

    if missing_ids:
        logger.warning(
            "%s: Missing labelled chunks: %s",
            question_data["id"],
            missing_ids,
        )

    return relevant_ids, missing_ids


# ============================================================
# 9. RETRIEVAL
# ============================================================


def retrieve_candidates(
    question: str,
    file_id: int,
    db=None,
) -> List[Document]:
    """Retrieve the top semantic search candidates."""

    if db is None:
        db = get_vectorstore()

    return db.similarity_search(
        query=question,
        k=TOP_K,
        filter={
            "file_id": file_id,
        },
    )


# ============================================================
# 10. RETRIEVAL METRICS
# ============================================================


def calculate_metrics(
    retrieved_ids: List[int],
    relevant_ids: Set[int],
    k: int = TOP_K,
) -> Dict[str, float]:
    """
    Calculate Precision@K, Recall@K, MRR@K and Hit Rate@K.
    """

    if k <= 0:
        raise ValueError("k must be positive.")

    if not relevant_ids:
        raise ValueError("At least one relevant chunk must be labelled.")

    # Remove duplicate retrieved IDs while preserving ranking.
    unique_ids = list(dict.fromkeys(retrieved_ids))

    retrieved_at_k = unique_ids[:k]

    matches = [chunk_id for chunk_id in retrieved_at_k if chunk_id in relevant_ids]

    precision = len(matches) / k

    recall = len(matches) / len(relevant_ids)

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(
        retrieved_at_k,
        start=1,
    ):

        if chunk_id in relevant_ids:
            reciprocal_rank = 1.0 / rank
            break

    hit_rate = 1.0 if matches else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "hit_rate": hit_rate,
    }


# ============================================================
# 11. DISPLAY RETRIEVAL RESULTS
# ============================================================


def display_retrieval_results(
    question: str,
    relevant_ids: Set[int],
    file_id: int,
    db=None,
):
    """Display retrieved candidates and calculate retrieval metrics."""

    retrieved_documents = retrieve_candidates(
        question=question,
        file_id=file_id,
        db=db,
    )

    retrieved_ids = []

    print("\n2. TOP SEMANTIC RETRIEVAL CANDIDATES")

    if not retrieved_documents:

        print("\nNo retrieval results found.")

    labelled_matches = 0

    for rank, document in enumerate(
        retrieved_documents,
        start=1,
    ):

        chunk_id = get_chunk_id(document)

        is_relevant = chunk_id is not None and chunk_id in relevant_ids

        if is_relevant:

            status = "RELEVANT"

            labelled_matches += 1

        else:

            status = "NOT LABELLED"

        if chunk_id is not None:
            retrieved_ids.append(chunk_id)

        print(f"\nRank {rank} | {status}")

        display_chunk(
            document,
            label=f"RETRIEVED RANK {rank}",
        )

    if relevant_ids:

        metrics = calculate_metrics(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
        )

    else:

        metrics = None

    return {
        "retrieved": len(retrieved_ids),
        "labelled_matches": labelled_matches,
        "retrieved_ids": retrieved_ids,
        "metrics": metrics,
    }


# ============================================================
# 12. MAIN VALIDATION PIPELINE
# ============================================================


def main():
    """Validate ground-truth labels against indexed chunks."""

    dataset = load_dataset()

    file_id = dataset["file_id"]

    questions = dataset["questions"]

    print("=" * 85)

    print("RAG EVALUATION LABEL VALIDATION")

    print("=" * 85)

    print(f"Dataset   : {dataset.get('dataset_name', 'Unnamed dataset')}")

    print(f"File ID   : {file_id}")

    print(f"Questions : {len(questions)}")

    print(f"Top-K     : {TOP_K}")

    # Initialize ChromaDB.
    db = get_vectorstore()

    # Load all chunks belonging to the selected document.
    chunk_map = build_chunk_map(
        file_id=file_id,
        db=db,
    )

    print(f"\nIndexed chunks found: {len(chunk_map)}")

    if not chunk_map:
        raise RuntimeError(f"No indexed chunks found for file_id={file_id}.")

    # --------------------------------------------------------
    # Aggregate statistics
    # --------------------------------------------------------

    total_labelled = 0

    total_missing = 0

    total_retrieved = 0

    total_retrieved_matches = 0

    questions_with_missing_labels = 0

    metric_results = {
        "precision": [],
        "recall": [],
        "mrr": [],
        "hit_rate": [],
    }

    # --------------------------------------------------------
    # Process questions
    # --------------------------------------------------------

    for question_data in questions:

        question_id = question_data["id"]

        question = question_data["question"]

        print("\n\n" + "=" * 85)

        print(f"{question_id}: {question}")

        print("=" * 85)

        relevant_ids, missing_ids = validate_question_labels(
            question_data=question_data,
            chunk_map=chunk_map,
        )

        total_labelled += len(relevant_ids)

        total_missing += len(missing_ids)

        if missing_ids:
            questions_with_missing_labels += 1

        print(f"\nAssigned relevant chunks: {sorted(relevant_ids)}")

        print(f"Missing labelled chunks: {missing_ids}")

        # ----------------------------------------------------
        # Assigned relevant chunks
        # ----------------------------------------------------

        print("\n1. ASSIGNED RELEVANT CHUNKS")

        for chunk_id in sorted(relevant_ids):

            document = chunk_map.get(chunk_id)

            if document is None:

                print(f"\n[WARNING] Chunk {chunk_id} not found.")

                continue

            display_chunk(
                document,
                label=f"ASSIGNED CHUNK {chunk_id}",
            )

        # ----------------------------------------------------
        # Semantic retrieval candidates
        # ----------------------------------------------------

        retrieval_stats = display_retrieval_results(
            question=question,
            relevant_ids=relevant_ids,
            file_id=file_id,
            db=db,
        )

        total_retrieved += retrieval_stats["retrieved"]

        total_retrieved_matches += retrieval_stats["labelled_matches"]

        metrics = retrieval_stats["metrics"]

        if metrics is not None:

            for metric, value in metrics.items():

                metric_results[metric].append(value)

            print("\n3. QUESTION-LEVEL METRICS")

            print(f"Precision@{TOP_K}: {metrics['precision']:.4f}")

            print(f"Recall@{TOP_K}: {metrics['recall']:.4f}")

            print(f"MRR@{TOP_K}: {metrics['mrr']:.4f}")

            print(f"Hit Rate@{TOP_K}: {metrics['hit_rate']:.4f}")

    # ========================================================
    # 13. VALIDATION SUMMARY
    # ========================================================

    print("\n\n" + "=" * 85)

    print("VALIDATION SUMMARY")

    print("=" * 85)

    print(f"Total questions              : {len(questions)}")

    print(f"Indexed chunks               : {len(chunk_map)}")

    print(f"Assigned relevant labels     : {total_labelled}")

    print(f"Missing labelled chunks      : {total_missing}")

    print(f"Questions with missing labels: {questions_with_missing_labels}")

    print(f"Total retrieved candidates   : {total_retrieved}")

    print(f"Retrieved labelled matches   : {total_retrieved_matches}")

    print("\nMACRO-AVERAGED METRICS")

    for metric, values in metric_results.items():

        average = sum(values) / len(values) if values else 0.0

        print(f"{metric.capitalize()}@{TOP_K}: {average:.4f}")

    print("\nValidation completed.")


# ============================================================
# 14. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except Exception:

        logger.exception("Label validation failed.")

        raise SystemExit(1)
