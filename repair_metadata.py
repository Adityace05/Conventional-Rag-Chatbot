from api.chroma_utils import vectorstore

FILE_ID = 1
ORIGINAL_FILENAME = "DIEM_Expanded_Research_Gaps_and_Architectures.pdf"


def repair_metadata():
    result = vectorstore.get(
        where={"file_id": FILE_ID},
        include=["metadatas"],
    )

    ids = result.get("ids", [])
    metadatas = result.get("metadatas", [])

    if not ids:
        print("No document chunks found.")
        return

    updated_metadatas = []

    for metadata in metadatas:
        metadata = metadata.copy()

        metadata["source"] = ORIGINAL_FILENAME

        page = metadata.get("page")

        if page is not None:
            metadata["page"] = int(page) + 1

        updated_metadatas.append(metadata)

    vectorstore._collection.update(
        ids=ids,
        metadatas=updated_metadatas,
    )

    print(f"Successfully repaired {len(ids)} chunks.")

    print("Filename:", ORIGINAL_FILENAME)
    print("Page numbering: 1-based")


if __name__ == "__main__":
    repair_metadata()
