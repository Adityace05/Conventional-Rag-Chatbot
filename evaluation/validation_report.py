import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from api.chroma_utils import vectorstore

DATASET_PATH = PROJECT_ROOT / "evaluation" / "dataset.json"
REPORT_PATH = PROJECT_ROOT / "evaluation" / "validation_report.txt"

TOP_K = 5
CONTENT_LENGTH = 1200


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def main():

    dataset = load_dataset()
    file_id = dataset.get("file_id")

    lines = []

    def write(text=""):
        lines.append(str(text))

    write("=" * 90)
    write("RAG RETRIEVAL LABEL VALIDATION REPORT")
    write("=" * 90)

    write(f"Dataset: {dataset['dataset_name']}")
    write(f"Total questions: {len(dataset['questions'])}")

    for question_data in dataset["questions"]:

        qid = question_data["id"]
        question = question_data["question"]

        relevant_ids = {int(x) for x in question_data["relevant_chunk_ids"]}

        retrieved = vectorstore.similarity_search(
            question, k=TOP_K, filter={"file_id": file_id}
        )

        retrieved_ids = [
            int(doc.metadata["chunk_index"])
            for doc in retrieved
            if doc.metadata.get("chunk_index") is not None
        ]

        matches = relevant_ids.intersection(retrieved_ids)
        missing = relevant_ids.difference(retrieved_ids)

        write("\n\n" + "=" * 90)
        write(f"{qid}: {question}")
        write(f"Assigned relevant chunks: {sorted(relevant_ids)}")
        write(f"Retrieved chunks: {retrieved_ids}")
        write(f"Matched assigned chunks: {sorted(matches)}")
        write(f"Assigned chunks not retrieved in top {TOP_K}: {sorted(missing)}")

        write("\nRETRIEVED CONTENT")

        for rank, doc in enumerate(retrieved, start=1):

            chunk_id = doc.metadata.get("chunk_index")

            status = "ASSIGNED RELEVANT" if chunk_id in relevant_ids else "NOT LABELLED"

            write("\n" + "-" * 80)
            write(f"Rank: {rank}")
            write(f"Chunk ID: {chunk_id}")
            write(f"Page: {doc.metadata.get('page')}")
            write(f"Status: {status}")
            write("-" * 80)

            write(doc.page_content[:CONTENT_LENGTH])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Validation completed.")
    print(f"Report saved at:\n{REPORT_PATH}")


if __name__ == "__main__":
    main()
