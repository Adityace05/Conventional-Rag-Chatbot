import argparse
import logging
import sys

from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT))

from api.chroma_utils import vectorstore

# ============================================================
# 1. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. METADATA REPAIR
# ============================================================


def repair_metadata(
    file_id: int,
    original_filename: Optional[str] = None,
    shift_pages: bool = False,
    apply_changes: bool = False,
):
    """
    Preview or repair metadata for a document in ChromaDB.

    Changes are previewed by default.
    Use apply_changes=True to persist modifications.

    Page numbers are only shifted when shift_pages=True.
    """

    if file_id <= 0:
        raise ValueError("file_id must be positive.")

    result = vectorstore.get(
        where={"file_id": file_id},
        include=[
            "metadatas",
        ],
    )

    ids = result.get("ids", [])
    metadatas = result.get("metadatas", [])

    if not ids:
        logger.warning(
            "No document chunks found for file_id=%s.",
            file_id,
        )
        return

    if len(ids) != len(metadatas):
        raise RuntimeError("ChromaDB returned mismatched IDs and metadata.")

    updated_metadatas = []

    changed_chunks = 0

    for metadata in metadatas:

        updated = dict(metadata or {})

        original = dict(updated)

        # Update source filename if provided.
        if original_filename:
            updated["source"] = original_filename

        # Shift page numbers only when explicitly requested.
        if shift_pages and updated.get("page") is not None:

            try:
                current_page = int(updated["page"])

                if current_page < 0:
                    raise ValueError(f"Invalid page number: {current_page}")

                updated["page"] = current_page + 1

            except (TypeError, ValueError) as error:
                raise ValueError(f"Could not convert page metadata: {error}") from error

        if updated != original:
            changed_chunks += 1

        updated_metadatas.append(updated)

    # --------------------------------------------------------
    # PREVIEW
    # --------------------------------------------------------

    print("\n========== METADATA REPAIR PREVIEW ==========")

    print(f"Document ID       : {file_id}")
    print(f"Total chunks      : {len(ids)}")
    print(f"Chunks to update  : {changed_chunks}")
    print(f"Filename update   : {original_filename or 'No change'}")
    print(f"Shift page numbers: {shift_pages}")
    print(f"Apply changes     : {apply_changes}")

    if changed_chunks == 0:
        print("\nNo metadata changes required.")
        return

    print("\nSample metadata:")

    for index in range(min(3, len(ids))):
        print(f"\nChunk ID: {ids[index]}")
        print(f"Before: {metadatas[index]}")
        print(f"After : {updated_metadatas[index]}")

    if not apply_changes:
        print(
            "\nDRY RUN: No changes were made. "
            "Run again with --apply to persist changes."
        )
        return

    # --------------------------------------------------------
    # APPLY CHANGES
    # --------------------------------------------------------

    vectorstore._collection.update(
        ids=ids,
        metadatas=updated_metadatas,
    )

    logger.info(
        "Metadata repair completed | File ID: %s | Updated chunks: %d",
        file_id,
        changed_chunks,
    )

    print(f"\nSuccessfully updated {changed_chunks} chunks.")


# ============================================================
# 3. COMMAND-LINE INTERFACE
# ============================================================


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Preview or repair ChromaDB document metadata."
    )

    parser.add_argument(
        "--file-id",
        type=int,
        default=1,
        help="Document ID to repair. Default: 1.",
    )

    parser.add_argument(
        "--filename",
        type=str,
        default=None,
        help="Correct original filename.",
    )

    parser.add_argument(
        "--shift-pages",
        action="store_true",
        help="Increase existing page numbers by one.",
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Persist changes. Without this flag, only preview changes.",
    )

    return parser.parse_args()


# ============================================================
# 4. MAIN
# ============================================================

if __name__ == "__main__":

    args = parse_arguments()

    try:
        repair_metadata(
            file_id=args.file_id,
            original_filename=args.filename,
            shift_pages=args.shift_pages,
            apply_changes=args.apply,
        )

    except Exception:

        logger.exception("Metadata repair failed.")

        raise SystemExit(1)
