import json
import logging
import sys

from pathlib import Path
from typing import Any, Dict, Optional

from langchain_core.documents import Document

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)

from api.chroma_utils import vectorstore

DATASET_PATH = PROJECT_ROOT / "evaluation" / "dataset.json"

TOP_K = 5
CONTENT_LENGTH = 700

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

        normalized_ids = []

        for chunk_id in relevant_ids:

            if (
                not isinstance(chunk_id, int)
                or isinstance(chunk_id, bool)
                or chunk_id < 0
            ):
                raise ValueError(
                    f"Invalid chunk ID for question {question_id}: " f"{chunk_id}"
                )

            normalized_ids.append(chunk_id)

        if len(normalized_ids) != len(set(normalized_ids)):
            raise ValueError(f"Duplicate relevant chunk IDs for {question_id}.")

    return dataset


# ============================================================
# 4. CHUNK METADATA HELPERS
# ============================================================


def get_chunk_id(
    item: Any,
) -> Optional[int]:
    """Extract the chunk index from a Document or metadata dictionary."""

    if isinstance(item, Document):
        metadata = item.metadata

    elif isinstance(item, dict):
        metadata = item

    else:
        return None

    if not isinstance(metadata, dict):
        return None

    chunk_id = metadata.get("chunk_index")

    try:
        if chunk_id is None:
            return None

        return int(chunk_id)

    except (TypeError, ValueError):
        return None


def build_chunk_map(
    file_id: int,
) -> Dict[int, Document]:
    """Load indexed chunks for the selected document."""

    collection_data = vectorstore.get(
        where={"file_id": file_id},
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

    for content, metadata in zip(
        contents,
        metadatas,
    ):

        if not isinstance(content, str) or not content.strip():
            continue

        metadata = metadata or {}

        chunk_id = get_chunk_id(metadata)

        if chunk_id is None:
            logger.warning("Skipping chunk with missing or invalid chunk_index.")
            continue

        if chunk_id in chunk_map:
            logger.warning(
                "Duplicate chunk index detected: %s",
                chunk_id,
            )

        chunk_map[chunk_id] = Document(
            page_content=content,
            metadata=metadata,
        )

    return chunk_map


# ============================================================
# 5. CHUNK DISPLAY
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
# 6. QUESTION VALIDATION
# ============================================================


def validate_question_labels(
    question_data: Dict[str, Any],
    chunk_map: Dict[int, Document],
):
    """Check whether assigned relevant chunks exist."""

    question_id = question_data["id"]
    relevant_ids = set(question_data["relevant_chunk_ids"])

    missing_ids = sorted(relevant_ids - set(chunk_map.keys()))

    if missing_ids:
        print(f"\n[WARNING] {question_id}: " f"Missing labelled chunks: {missing_ids}")

    return relevant_ids, missing_ids


# ============================================================
# 7. SEMANTIC RETRIEVAL VALIDATION
# ============================================================


def retrieve_candidates(
    question: str,
    file_id: int,
):
    """Retrieve top semantic search candidates for a question."""

    return vectorstore.similarity_search(
        query=question,
        k=TOP_K,
        filter={
            "file_id": file_id,
        },
    )


def display_retrieval_results(
    question: str,
    relevant_ids: set,
    file_id: int,
):
    """Display semantic retrieval results and label matches."""

    retrieved_documents = retrieve_candidates(
        question=question,
        file_id=file_id,
    )

    if not retrieved_documents:
        print("\nNo retrieval results found.")
        return {
            "retrieved": 0,
            "labelled_matches": 0,
        }

    labelled_matches = 0

    print("\n2. TOP SEMANTIC RETRIEVAL CANDIDATES")

    for rank, document in enumerate(
        retrieved_documents,
        start=1,
    ):

        chunk_id = get_chunk_id(document)

        is_relevant = chunk_id in relevant_ids

        if is_relevant:
            status = "RELEVANT"
            labelled_matches += 1
        else:
            status = "NOT LABELLED"

        print(f"\nRank {rank} | {status}")

        display_chunk(
            document,
            label=f"RETRIEVED RANK {rank}",
        )

    return {
        "retrieved": len(retrieved_documents),
        "labelled_matches": labelled_matches,
    }


# ============================================================
# 8. MAIN VALIDATION PIPELINE
# ============================================================


def main():
    """Validate retrieval labels against indexed ChromaDB chunks."""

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

    # Load chunks belonging only to the selected document.
    chunk_map = build_chunk_map(file_id)

    print(f"\nIndexed chunks found: {len(chunk_map)}")

    if not chunk_map:
        raise RuntimeError(f"No indexed chunks found for file_id={file_id}.")

    total_labelled = 0
    total_missing = 0
    total_retrieved_matches = 0
    total_retrieved = 0

    for question_data in questions:

        question_id = question_data["id"]
        question = question_data["question"]

        print("\n\n" + "=" * 85)
        print(f"{question_id}: {question}")
        print("=" * 85)

        relevant_ids, missing_ids = validate_question_labels(
            question_data,
            chunk_map,
        )

        total_labelled += len(relevant_ids)
        total_missing += len(missing_ids)

        print("\nAssigned relevant chunks: " f"{sorted(relevant_ids)}")

        # ------------------------------------------
        # Assigned relevant chunks
        # ------------------------------------------

        print("\n1. ASSIGNED RELEVANT CHUNKS")

        if not relevant_ids:
            print("No relevant chunks assigned to this question.")

        for chunk_id in sorted(relevant_ids):

            document = chunk_map.get(chunk_id)

            if document is None:
                print(f"\n[WARNING] Chunk {chunk_id} not found.")
                continue

            display_chunk(
                document,
                label=f"ASSIGNED CHUNK {chunk_id}",
            )

        # ------------------------------------------
        # Semantic retrieval candidates
        # ------------------------------------------

        retrieval_stats = display_retrieval_results(
            question=question,
            relevant_ids=relevant_ids,
            file_id=file_id,
        )

        total_retrieved += retrieval_stats["retrieved"]

        total_retrieved_matches += retrieval_stats["labelled_matches"]

    # ========================================================
    # 9. VALIDATION SUMMARY
    # ========================================================

    print("\n\n" + "=" * 85)
    print("VALIDATION SUMMARY")
    print("=" * 85)

    print(f"Total questions              : {len(questions)}")

    print(f"Indexed chunks               : {len(chunk_map)}")

    print(f"Assigned relevant labels     : {total_labelled}")

    print(f"Missing labelled chunks      : {total_missing}")

    print(f"Total retrieved candidates   : {total_retrieved}")

    print(f"Retrieved labelled matches   : {total_retrieved_matches}")

    if total_retrieved > 0:

        match_rate = (total_retrieved_matches / total_retrieved) * 100

        print(f"Retrieved label match rate   : {match_rate:.2f}%")

    print("\nValidation completed.")


# ============================================================
# 10. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        logger.exception(
            "Label validation failed: %s",
            error,
        )

        raise SystemExit(1)
