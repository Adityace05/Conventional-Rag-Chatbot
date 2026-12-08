import json
import logging
import sys

from pathlib import Path
from typing import Any, Dict, List

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from api.chroma_utils import vectorstore

DATASET_PATH = PROJECT_ROOT / "evaluation" / "dataset.json"

REPORT_PATH = PROJECT_ROOT / "evaluation" / "validation_report.txt"

TOP_K = 5
CONTENT_LENGTH = 1200

logger = logging.getLogger(__name__)


# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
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

        if question_id is None:
            raise ValueError(f"Missing question ID at index {index}.")

        if question_id in seen_ids:
            raise ValueError(f"Duplicate question ID: {question_id}")

        seen_ids.add(question_id)

        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Invalid question for ID: {question_id}")

        if not isinstance(relevant_ids, list):
            raise ValueError(f"relevant_chunk_ids must be a list: {question_id}")

        for chunk_id in relevant_ids:

            if (
                not isinstance(chunk_id, int)
                or isinstance(chunk_id, bool)
                or chunk_id < 0
            ):
                raise ValueError(f"Invalid chunk ID for {question_id}: {chunk_id}")

        if len(relevant_ids) != len(set(relevant_ids)):
            raise ValueError(f"Duplicate relevant chunk IDs for {question_id}.")

    return dataset


# ============================================================
# 4. CHUNK RETRIEVAL
# ============================================================


def retrieve_chunks(
    question: str,
    file_id: int,
):
    """Retrieve top semantic search results for one question."""

    return vectorstore.similarity_search(
        query=question,
        k=TOP_K,
        filter={
            "file_id": file_id,
        },
    )


# ============================================================
# 5. REPORT GENERATION
# ============================================================


def generate_report(
    dataset: Dict[str, Any],
) -> List[str]:
    """Generate the complete retrieval label validation report."""

    file_id = dataset["file_id"]
    questions = dataset["questions"]

    lines = []

    def write(content=""):
        lines.append(str(content))

    # Summary statistics.
    total_questions = len(questions)
    total_labels = 0
    total_matches = 0
    total_missing_labels = 0
    total_retrieved = 0
    questions_with_match = 0
    questions_without_match = 0

    write("=" * 90)
    write("RAG RETRIEVAL LABEL VALIDATION REPORT")
    write("=" * 90)

    write(f"Dataset: {dataset.get('dataset_name', 'Unnamed dataset')}")

    write(f"File ID: {file_id}")
    write(f"Total questions: {total_questions}")
    write(f"Retrieval method: Semantic similarity")
    write(f"Top-K: {TOP_K}")

    # Process every question.
    for question_data in questions:

        question_id = question_data["id"]
        question = question_data["question"]

        relevant_ids = set(question_data["relevant_chunk_ids"])

        retrieved_documents = retrieve_chunks(
            question=question,
            file_id=file_id,
        )

        retrieved_ids = []

        for document in retrieved_documents:

            chunk_id = document.metadata.get("chunk_index")

            if chunk_id is None:
                continue

            try:
                retrieved_ids.append(int(chunk_id))

            except (TypeError, ValueError):
                logger.warning(
                    "Invalid chunk index for question %s: %s",
                    question_id,
                    chunk_id,
                )

        matches = relevant_ids.intersection(retrieved_ids)

        missing = relevant_ids.difference(retrieved_ids)

        total_labels += len(relevant_ids)
        total_matches += len(matches)
        total_missing_labels += len(missing)
        total_retrieved += len(retrieved_documents)

        if matches:
            questions_with_match += 1
        else:
            questions_without_match += 1

        # Question-level report.
        write("\n\n" + "=" * 90)
        write(f"{question_id}: {question}")
        write("=" * 90)

        write(f"Assigned relevant chunks: {sorted(relevant_ids)}")

        write(f"Retrieved chunks: {retrieved_ids}")

        write(f"Matched assigned chunks: {sorted(matches)}")

        write(f"Assigned chunks not retrieved in top {TOP_K}: " f"{sorted(missing)}")

        if not relevant_ids:
            write("WARNING: No relevant chunks are labelled for this question.")

        # Retrieval metrics for this question.
        precision = (
            len(matches) / len(retrieved_documents) if retrieved_documents else 0.0
        )

        recall = len(matches) / len(relevant_ids) if relevant_ids else 0.0

        write("\nQUESTION-LEVEL METRICS")

        write(f"Precision@{TOP_K}: {precision:.4f}")

        write(f"Recall@{TOP_K}: {recall:.4f}")

        write(f"Relevant chunks retrieved: {len(matches)}")

        # Retrieved content.
        write("\nRETRIEVED CONTENT")

        if not retrieved_documents:
            write("No documents retrieved.")

        for rank, document in enumerate(
            retrieved_documents,
            start=1,
        ):

            chunk_id = document.metadata.get("chunk_index")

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
            write(f"Page: {document.metadata.get('page')}")
            write(f"Filename: {document.metadata.get('source')}")
            write(f"Status: {status}")
            write("-" * 80)

            content = document.page_content or ""

            write(content[:CONTENT_LENGTH])

            if len(content) > CONTENT_LENGTH:
                write("... [truncated]")

    # ========================================================
    # OVERALL SUMMARY
    # ========================================================

    overall_precision = total_matches / total_retrieved if total_retrieved else 0.0

    overall_recall = total_matches / total_labels if total_labels else 0.0

    f1_score = (
        2 * overall_precision * overall_recall / (overall_precision + overall_recall)
        if overall_precision + overall_recall > 0
        else 0.0
    )

    write("\n\n" + "=" * 90)
    write("OVERALL VALIDATION SUMMARY")
    write("=" * 90)

    write(f"Total questions: {total_questions}")

    write(f"Total assigned relevant labels: {total_labels}")

    write(f"Total retrieved chunks: {total_retrieved}")

    write(f"Total matched labels: {total_matches}")

    write(f"Total labels not retrieved: {total_missing_labels}")

    write(f"Questions with at least one match: {questions_with_match}")

    write(f"Questions without a match: {questions_without_match}")

    write("\nOVERALL METRICS")

    write(f"Precision@{TOP_K}: {overall_precision:.4f}")

    write(f"Recall@{TOP_K}: {overall_recall:.4f}")

    write(f"F1@{TOP_K}: {f1_score:.4f}")

    write("\n" + "=" * 90)
    write("END OF REPORT")
    write("=" * 90)

    return lines


# ============================================================
# 6. SAVE REPORT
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

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        file.write("\n".join(lines))

    temporary_path.replace(REPORT_PATH)


# ============================================================
# 7. MAIN
# ============================================================


def main():

    dataset = load_dataset()

    logger.info(
        "Starting label validation | Questions: %d",
        len(dataset["questions"]),
    )

    report_lines = generate_report(dataset)

    save_report(report_lines)

    print("\nValidation completed.")
    print(f"Report saved at:\n{REPORT_PATH}")


if __name__ == "__main__":

    try:
        main()

    except Exception:

        logger.exception("Validation report generation failed.")

        raise SystemExit(1)
