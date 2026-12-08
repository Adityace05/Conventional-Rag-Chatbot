import logging
import os
import threading
from typing import List, Optional

import numpy as np
from dotenv import load_dotenv
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

logger = logging.getLogger(__name__)

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)

RERANKER_TOP_N = int(os.getenv("RERANKER_TOP_N", "20"))

RERANKER_TOP_K = int(os.getenv("RERANKER_TOP_K", "5"))

RERANKER_BATCH_SIZE = int(os.getenv("RERANKER_BATCH_SIZE", "16"))

RERANKER_MAX_LENGTH = int(os.getenv("RERANKER_MAX_LENGTH", "512"))


# ============================================================
# 2. VALIDATE CONFIGURATION
# ============================================================

if RERANKER_TOP_N <= 0:
    raise ValueError("RERANKER_TOP_N must be positive.")

if RERANKER_TOP_K <= 0:
    raise ValueError("RERANKER_TOP_K must be positive.")

if RERANKER_BATCH_SIZE <= 0:
    raise ValueError("RERANKER_BATCH_SIZE must be positive.")

if RERANKER_MAX_LENGTH <= 0:
    raise ValueError("RERANKER_MAX_LENGTH must be positive.")


# ============================================================
# 3. MODEL MANAGEMENT
# ============================================================

_model: Optional[CrossEncoder] = None

_model_lock = threading.Lock()


def get_reranker() -> CrossEncoder:
    """
    Load the Cross-Encoder model lazily.

    The model is initialized only once and reused for
    subsequent reranking requests.
    """

    global _model

    if _model is None:

        with _model_lock:

            if _model is None:

                logger.info(
                    "Loading Cross-Encoder model: %s",
                    RERANKER_MODEL,
                )

                _model = CrossEncoder(
                    model_name=RERANKER_MODEL,
                    max_length=RERANKER_MAX_LENGTH,
                )

                logger.info("Cross-Encoder model loaded successfully.")

    return _model


# ============================================================
# 4. INPUT VALIDATION
# ============================================================


def validate_documents(
    documents: List[Document],
) -> List[Document]:
    """Remove invalid or empty document chunks."""

    valid_documents = []

    for document in documents:

        if not isinstance(document, Document):
            logger.warning("Skipping invalid document object.")
            continue

        if not document.page_content or not document.page_content.strip():
            continue

        valid_documents.append(document)

    return valid_documents


# ============================================================
# 5. DOCUMENT RERANKING
# ============================================================


def rerank_documents(
    query: str,
    documents: List[Document],
    top_n: Optional[int] = None,
    top_k: Optional[int] = None,
) -> List[Document]:
    """
    Rerank retrieved document chunks using a Cross-Encoder.

    Args:
        query:
            User query used to evaluate document relevance.

        documents:
            Candidate documents from the retrieval stage.

        top_n:
            Maximum number of candidate documents to rerank.

        top_k:
            Number of final documents to return.

    Returns:
        Documents sorted by Cross-Encoder relevance score.
    """

    if not documents:
        return []

    result_limit = top_k if top_k is not None else RERANKER_TOP_K

    candidate_limit = top_n if top_n is not None else RERANKER_TOP_N

    if result_limit <= 0 or candidate_limit <= 0:
        raise ValueError("top_n and top_k must be positive.")

    valid_documents = validate_documents(documents)

    if not valid_documents:
        logger.warning("No valid documents available for reranking.")
        return []

    candidates = valid_documents[:candidate_limit]

    # Avoid unnecessary model inference.
    if len(candidates) == 1:
        return candidates[:result_limit]

    # If query is empty, preserve original retrieval order.
    if not query or not query.strip():
        logger.warning("Empty query received. Returning original retrieval order.")
        return candidates[:result_limit]

    try:

        reranker = get_reranker()

        # Create query-document pairs.
        pairs = [
            (
                query.strip(),
                document.page_content,
            )
            for document in candidates
        ]

        logger.info(
            "Reranking started | Candidates: %d | Model: %s",
            len(pairs),
            RERANKER_MODEL,
        )

        scores = reranker.predict(
            pairs,
            batch_size=RERANKER_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        scores = np.asarray(scores).reshape(-1)

        if len(scores) != len(candidates):
            raise RuntimeError("Cross-Encoder returned an unexpected number of scores.")

        if not np.isfinite(scores).all():
            raise RuntimeError("Cross-Encoder returned invalid relevance scores.")

        # Sort documents by relevance score.
        ranked_results = sorted(
            zip(candidates, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        reranked_documents = []

        for document, score in ranked_results[:result_limit]:

            document.metadata = document.metadata or {}

            document.metadata["rerank_score"] = float(score)

            reranked_documents.append(document)

        logger.info(
            "Reranking completed | Candidates: %d | Selected: %d",
            len(candidates),
            len(reranked_documents),
        )

        return reranked_documents

    except Exception:

        logger.exception(
            "Cross-Encoder reranking failed. " "Returning original retrieval results."
        )

        return candidates[:result_limit]
