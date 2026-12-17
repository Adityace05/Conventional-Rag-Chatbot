import json
import logging
import os
import sys

from pathlib import Path
from typing import Any, Dict, List, Optional

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATASET_PATH = PROJECT_ROOT / "evaluation" / "dataset.json"

REPORT_PATH = PROJECT_ROOT / "evaluation" / "validation_report.txt"

TOP_K = int(os.getenv("VALIDATION_TOP_K", "5"))

CONTENT_LENGTH = int(os.getenv("VALIDATION_CONTENT_LENGTH", "1200"))

logger = logging.getLogger(__name__)


# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


# ============================================================
# 3. CONFIGURATION VALIDATION
# ============================================================


def validate_configuration():
    """Validate report configuration."""

    if TOP_K <= 0:
        raise ValueError("TOP_K must be positive.")

    if CONTENT_LENGTH <= 0:
        raise ValueError("CONTENT_LENGTH must be positive.")


# ============================================================
# 4. DATASET VALIDATION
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

        normalized_ids = []

        for chunk_id in relevant_ids:

            if (
                not isinstance(chunk_id, int)
                or isinstance(chunk_id, bool)
                or chunk_id < 0
            ):
                raise ValueError(f"Invalid chunk ID for {question_id}: {chunk_id}")

            normalized_ids.append(chunk_id)

        if len(normalized_ids) != len(set(normalized_ids)):
            raise ValueError(f"Duplicate relevant chunk IDs: {question_id}")

        item["relevant_chunk_ids"] = normalized_ids

    return dataset


# ============================================================
# 5. VECTOR STORE INITIALIZATION
# ============================================================


def get_vectorstore():
    """
    Initialize ChromaDB only when retrieval is required.

    This allows dataset validation and metric calculations
    to be tested without loading embedding models.
    """

    from api.chroma_utils import vectorstore

    return vectorstore


# ============================================================
# 6. CHUNK RETRIEVAL
# ============================================================


def retrieve_chunks(
    question: str,
    file_id: int,
    db=None,
) -> List:
    """Retrieve top semantic search results for one question."""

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
# 7. CHUNK ID EXTRACTION
# ============================================================


def extract_chunk_ids(
    documents: List,
    expected_file_id: int,
) -> List[int]:
    """
    Extract chunk IDs while validating metadata.

    Duplicate chunks are removed while preserving ranking order.
    """

    retrieved_ids = []
    seen_ids = set()

    for document in documents:

        metadata = document.metadata or {}

        actual_file_id = metadata.get("file_id")

        if actual_file_id is None:
            logger.warning("Skipping document without file_id metadata.")
            continue

        try:
            actual_file_id = int(actual_file_id)

        except (TypeError, ValueError):
            logger.warning(
                "Invalid file_id metadata: %s",
                actual_file_id,
            )
            continue

        if actual_file_id != expected_file_id:
            logger.warning(
                "Skipping document from unexpected file_id: %s",
                actual_file_id,
            )
            continue

        chunk_id = metadata.get("chunk_index")

        if chunk_id is None:
            logger.warning("Skipping document without chunk_index.")
            continue

        try:
            chunk_id = int(chunk_id)

        except (TypeError, ValueError):
            logger.warning(
                "Invalid chunk_index: %s",
                chunk_id,
            )
            continue

        if chunk_id < 0:
            continue

        if chunk_id in seen_ids:
            continue

        seen_ids.add(chunk_id)
        retrieved_ids.append(chunk_id)

    return retrieved_ids


# ============================================================
# 8. RETRIEVAL METRICS
# ============================================================


def calculate_metrics(
    retrieved_ids: List[int],
    relevant_ids: set,
    k: int = TOP_K,
) -> Dict[str, float]:
    """
    Calculate Precision@K, Recall@K, MRR@K and Hit Rate@K.
    """

    if k <= 0:
        raise ValueError("k must be positive.")

    if not relevant_ids:
        raise ValueError("At least one relevant chunk must be labelled.")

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
# 9. REPORT GENERATION
# ============================================================


def generate_report(
    dataset: Dict[str, Any],
    db=None,
) -> List[str]:
    """Generate the complete retrieval label validation report."""

    file_id = dataset["file_id"]

    questions = dataset["questions"]

    lines = []

    def write(content=""):
        lines.append(str(content))

    # --------------------------------------------------------
    # Overall statistics
    # --------------------------------------------------------

    total_questions = len(questions)

    total_labels = 0
    total_matches = 0
    total_retrieved = 0

    questions_with_match = 0
    questions_without_match = 0

    metric_results = {
        "precision": [],
        "recall": [],
        "mrr": [],
        "hit_rate": [],
    }

    write("=" * 90)
    write("RAG RETRIEVAL LABEL VALIDATION REPORT")
    write("=" * 90)

    write(f"Dataset: {dataset.get('dataset_name', 'Unnamed dataset')}")

    write(f"File ID: {file_id}")

    write(f"Total questions: {total_questions}")

    write("Retrieval method: Semantic similarity")

    write(f"Top-K: {TOP_K}")

    # --------------------------------------------------------
    # Process every question
    # --------------------------------------------------------

    for question_data in questions:

        question_id = question_data["id"]

        question = question_data["question"]

        relevant_ids = set(question_data["relevant_chunk_ids"])

        retrieved_documents = retrieve_chunks(
            question=question,
            file_id=file_id,
            db=db,
        )

        retrieved_ids = extract_chunk_ids(
            documents=retrieved_documents,
            expected_file_id=file_id,
        )

        matches = relevant_ids.intersection(retrieved_ids)

        missing = relevant_ids.difference(retrieved_ids)

        metrics = calculate_metrics(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
        )

        # Update aggregate statistics.
        total_labels += len(relevant_ids)

        total_matches += len(matches)

        total_retrieved += min(
            len(retrieved_ids),
            TOP_K,
        )

        if matches:
            questions_with_match += 1
        else:
            questions_without_match += 1

        for metric, value in metrics.items():
            metric_results[metric].append(value)

        # ----------------------------------------------------
        # Question-level report
        # ----------------------------------------------------

        write("\n\n" + "=" * 90)

        write(f"{question_id}: {question}")

        write("=" * 90)

        write(f"Assigned relevant chunks: {sorted(relevant_ids)}")

        write(f"Retrieved chunks: {retrieved_ids[:TOP_K]}")

        write(f"Matched assigned chunks: {sorted(matches)}")

        write(f"Assigned chunks not retrieved: {sorted(missing)}")

        write("\nQUESTION-LEVEL METRICS")

        write(f"Precision@{TOP_K}: {metrics['precision']:.4f}")

        write(f"Recall@{TOP_K}: {metrics['recall']:.4f}")

        write(f"MRR@{TOP_K}: {metrics['mrr']:.4f}")

        write(f"Hit Rate@{TOP_K}: {metrics['hit_rate']:.4f}")

        # ----------------------------------------------------
        # Retrieved content
        # ----------------------------------------------------

        write("\nRETRIEVED CONTENT")

        if not retrieved_documents:
            write("No documents retrieved.")

        for rank, document in enumerate(
            retrieved_documents[:TOP_K],
            start=1,
        ):

            metadata = document.metadata or {}

            chunk_id = metadata.get("chunk_index")

            try:
                normalized_chunk_id = int(chunk_id) if chunk_id is not None else None

            except (TypeError, ValueError):
                normalized_chunk_id = None

            status = (
                "ASSIGNED RELEVANT"
                if normalized_chunk_id in relevant_ids
                else "NOT LABELLED"
            )

            write("\n" + "-" * 80)

            write(f"Rank: {rank}")

            write(f"Chunk ID: {chunk_id}")

            write(f"Page: {metadata.get('page')}")

            write(f"Filename: {metadata.get('source')}")

            write(f"Status: {status}")

            write("-" * 80)

            content = document.page_content or ""

            write(content[:CONTENT_LENGTH])

            if len(content) > CONTENT_LENGTH:
                write("... [truncated]")

    # ========================================================
    # 10. AGGREGATE METRICS
    # ========================================================

    # Macro averages:
    # Calculate each question's metric independently,
    # then average across questions.

    macro_metrics = {
        metric: (sum(values) / len(values) if values else 0.0)
        for metric, values in metric_results.items()
    }

    # Micro metrics:
    # Aggregate all retrieved and relevant chunk counts.

    micro_precision = (
        total_matches / (total_questions * TOP_K) if total_questions else 0.0
    )

    micro_recall = total_matches / total_labels if total_labels else 0.0

    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall > 0
        else 0.0
    )

    # ========================================================
    # 11. FINAL REPORT
    # ========================================================

    write("\n\n" + "=" * 90)

    write("OVERALL VALIDATION SUMMARY")

    write("=" * 90)

    write(f"Total questions: {total_questions}")

    write(f"Total assigned relevant labels: {total_labels}")

    write(f"Total retrieved chunks: {total_retrieved}")

    write(f"Total matched labels: {total_matches}")

    write(f"Questions with at least one match: {questions_with_match}")

    write(f"Questions without a match: {questions_without_match}")

    write("\nMACRO-AVERAGED METRICS")

    for metric, value in macro_metrics.items():

        write(f"{metric.capitalize()}@{TOP_K}: {value:.4f}")

    write("\nMICRO-AVERAGED METRICS")

    write(f"Precision@{TOP_K}: {micro_precision:.4f}")

    write(f"Recall@{TOP_K}: {micro_recall:.4f}")

    write(f"F1@{TOP_K}: {micro_f1:.4f}")

    write("\n" + "=" * 90)

    write("END OF REPORT")

    write("=" * 90)

    return lines


# ============================================================
# 12. SAVE REPORT
# ============================================================


def save_report(
    lines: List[str],
):
    """Save the report using atomic file replacement."""

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = REPORT_PATH.with_suffix(".tmp")

    try:

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            file.write("\n".join(lines))

        temporary_path.replace(REPORT_PATH)

    except Exception:

        temporary_path.unlink(missing_ok=True)

        raise


# ============================================================
# 13. MAIN
# ============================================================


def main():

    validate_configuration()

    dataset = load_dataset()

    logger.info(
        "Starting label validation | Questions: %d",
        len(dataset["questions"]),
    )

    db = get_vectorstore()

    report_lines = generate_report(
        dataset=dataset,
        db=db,
    )

    save_report(report_lines)

    print("\nValidation completed.")

    print(f"Report saved at:\n{REPORT_PATH}")


# ============================================================
# 14. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except Exception:

        logger.exception("Validation report generation failed.")

        raise SystemExit(1)
