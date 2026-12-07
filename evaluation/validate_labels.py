import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from api.chroma_utils import vectorstore

DATASET_PATH = PROJECT_ROOT / "evaluation" / "dataset.json"

TOP_K = 5
CONTENT_LENGTH = 700


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def get_chunk_id(item):
    # Supports both LangChain Documents and metadata dictionaries.
    if hasattr(item, "metadata"):
        metadata = item.metadata
    else:
        metadata = item

    chunk_id = metadata.get("chunk_index")

    return int(chunk_id) if chunk_id is not None else None


def display_chunk(document, label="CHUNK"):
    metadata = document.metadata

    print(f"\n[{label}]")
    print(f"Chunk ID : {metadata.get('chunk_index')}")
    print(f"Page     : {metadata.get('page')}")
    print(f"Filename : {metadata.get('source')}")
    print("-" * 75)

    content = document.page_content.strip()

    print(content[:CONTENT_LENGTH])

    if len(content) > CONTENT_LENGTH:
        print("... [truncated]")


def main():

    dataset = load_dataset()
    file_id = dataset.get("file_id")

    print("=" * 85)
    print("RAG EVALUATION LABEL VALIDATION")
    print("=" * 85)

    print(f"Dataset: {dataset['dataset_name']}")
    print(f"Questions: {len(dataset['questions'])}")

    collection_data = vectorstore.get(
        where={"file_id": file_id}, include=["documents", "metadatas"]
    )

    documents = collection_data.get("documents") or []
    metadatas = collection_data.get("metadatas") or []

    from langchain_core.documents import Document

    chunk_map = {}

    for content, metadata in zip(documents, metadatas):

        metadata = metadata or {}
        chunk_id = get_chunk_id(metadata)

        if chunk_id is not None:
            chunk_map[chunk_id] = Document(page_content=content, metadata=metadata)

    print(f"\nIndexed chunks found: {len(chunk_map)}")

    for question_data in dataset["questions"]:

        question_id = question_data["id"]
        question = question_data["question"]

        relevant_ids = {
            int(chunk_id) for chunk_id in question_data["relevant_chunk_ids"]
        }

        print("\n\n" + "=" * 85)
        print(f"{question_id}: {question}")
        print(f"Assigned relevant chunks: {sorted(relevant_ids)}")
        print("=" * 85)

        # ------------------------------------------
        # Assigned relevant chunks
        # ------------------------------------------

        print("\n1. ASSIGNED RELEVANT CHUNKS")

        for chunk_id in sorted(relevant_ids):

            document = chunk_map.get(chunk_id)

            if document is None:
                print(f"\n[WARNING] Chunk {chunk_id} not found.")
                continue

            display_chunk(document, label=f"ASSIGNED CHUNK {chunk_id}")

        # ------------------------------------------
        # Semantic retrieval candidates
        # ------------------------------------------

        print("\n\n2. TOP SEMANTIC RETRIEVAL CANDIDATES")

        retrieved_documents = vectorstore.similarity_search(
            question, k=TOP_K, filter={"file_id": file_id}
        )

        for rank, document in enumerate(retrieved_documents, start=1):

            chunk_id = get_chunk_id(document)

            status = "RELEVANT" if chunk_id in relevant_ids else "NOT LABELLED"

            print(f"\nRank {rank} | {status}")

            display_chunk(document, label=f"RETRIEVED RANK {rank}")

    print("\n\nValidation completed.")


if __name__ == "__main__":
    main()
