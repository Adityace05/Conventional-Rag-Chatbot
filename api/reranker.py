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
).strip()

RERANKER_TOP_N = int(os.getenv("RERANKER_TOP_N", "20"))

RERANKER_TOP_K = int(os.getenv("RERANKER_TOP_K", "5"))

RERANKER_BATCH_SIZE = int(os.getenv("RERANKER_BATCH_SIZE", "16"))

RERANKER_MAX_LENGTH = int(os.getenv("RERANKER_MAX_LENGTH", "512"))

RERANKER_ENABLED = os.getenv(
    "RERANK_ENABLED",
    "true",
).strip().lower() in {
    "true",
    "1",
    "yes",
    "on",
}


# ============================================================
# 2. CONFIGURATION VALIDATION
# ============================================================


def validate_configuration() -> None:
    """Validate Cross-Encoder configuration."""

    if not RERANKER_MODEL:
        raise ValueError("RERANKER_MODEL cannot be empty.")

    if RERANKER_TOP_N <= 0:
        raise ValueError("RERANKER_TOP_N must be positive.")

    if RERANKER_TOP_K <= 0:
        raise ValueError("RERANKER_TOP_K must be positive.")

    if RERANKER_BATCH_SIZE <= 0:
        raise ValueError("RERANKER_BATCH_SIZE must be positive.")

    if RERANKER_MAX_LENGTH <= 0:
        raise ValueError("RERANKER_MAX_LENGTH must be positive.")


validate_configuration()


# ============================================================
# 3. MODEL MANAGEMENT
# ============================================================

_model: Optional[CrossEncoder] = None

_model_lock = threading.Lock()
_inference_lock = threading.Lock()


def get_reranker() -> CrossEncoder:
    """
    Load the Cross-Encoder lazily.

    The model is initialized only when reranking is first required.

    Subsequent requests reuse the same model instance.
    """

    global _model

    if _model is None:

        with _model_lock:

            if _model is None:

                logger.info(
                    "Loading Cross-Encoder | Model: %s",
                    RERANKER_MODEL,
                )

                model = CrossEncoder(
                    model_name=RERANKER_MODEL,
                    max_length=RERANKER_MAX_LENGTH,
                )

                _model = model

                logger.info("Cross-Encoder loaded successfully.")

    return _model


# ============================================================
# 4. INPUT VALIDATION
# ============================================================


def validate_documents(
    documents: List[Document],
) -> List[Document]:
    """Remove invalid or empty document chunks."""

    if not isinstance(documents, list):
        raise TypeError("documents must be a list.")

    valid_documents = []

    for document in documents:

        if not isinstance(document, Document):

            logger.warning("Skipping invalid document object.")

            continue

        if not isinstance(document.page_content, str):
            continue

        if not document.page_content.strip():
            continue

        valid_documents.append(document)

    return valid_documents


# ============================================================
# 5. CROSS-ENCODER INFERENCE
# ============================================================


def calculate_relevance_scores(
    query: str,
    documents: List[Document],
) -> np.ndarray:
    """
    Calculate query-document relevance scores.

    Cross-Encoder jointly processes each query-document pair
    rather than independently generating embeddings.
    """

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not documents:
        return np.array([], dtype=np.float64)

    reranker = get_reranker()

    pairs = [
        (
            query.strip(),
            document.page_content,
        )
        for document in documents
    ]

    with _inference_lock:

        scores = reranker.predict(
            pairs,
            batch_size=RERANKER_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

    scores = np.asarray(
        scores,
        dtype=np.float64,
    ).reshape(-1)

    if len(scores) != len(documents):
        raise RuntimeError("Cross-Encoder returned an unexpected number of scores.")

    if not np.isfinite(scores).all():
        raise RuntimeError("Cross-Encoder returned invalid relevance scores.")

    return scores


# ============================================================
# 6. DOCUMENT RERANKING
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
            User query.

        documents:
            Candidate documents from initial retrieval.

        top_n:
            Maximum number of candidates considered.

        top_k:
            Number of final documents returned.

    Returns:
        Documents sorted by relevance score.
    """

    if not isinstance(query, str):
        raise TypeError("query must be a string.")

    if not isinstance(documents, list):
        raise TypeError("documents must be a list.")

    if not documents:
        return []

    candidate_limit = top_n if top_n is not None else RERANKER_TOP_N

    result_limit = top_k if top_k is not None else RERANKER_TOP_K

    if (
        not isinstance(candidate_limit, int)
        or isinstance(candidate_limit, bool)
        or candidate_limit <= 0
    ):
        raise ValueError("top_n must be a positive integer.")

    if (
        not isinstance(result_limit, int)
        or isinstance(result_limit, bool)
        or result_limit <= 0
    ):
        raise ValueError("top_k must be a positive integer.")

    # --------------------------------------------------------
    # STEP 1: Validate candidates
    # --------------------------------------------------------

    valid_documents = validate_documents(documents)

    if not valid_documents:

        logger.warning("No valid documents available for reranking.")

        return []

    candidates = valid_documents[:candidate_limit]

    result_limit = min(
        result_limit,
        len(candidates),
    )

    # --------------------------------------------------------
    # STEP 2: Handle disabled reranking
    # --------------------------------------------------------

    if not RERANKER_ENABLED:

        logger.info("Reranking disabled. Returning original retrieval order.")

        return candidates[:result_limit]

    # --------------------------------------------------------
    # STEP 3: Handle edge cases
    # --------------------------------------------------------

    if len(candidates) == 1:
        return candidates[:result_limit]

    if not query.strip():

        logger.warning("Empty query received. Returning original retrieval order.")

        return candidates[:result_limit]

    try:

        # ----------------------------------------------------
        # STEP 4: Calculate relevance scores
        # ----------------------------------------------------

        logger.info(
            "Reranking started | Candidates: %d | Model: %s",
            len(candidates),
            RERANKER_MODEL,
        )

        scores = calculate_relevance_scores(
            query=query,
            documents=candidates,
        )

        # ----------------------------------------------------
        # STEP 5: Sort documents by relevance
        # ----------------------------------------------------

        # Stable sorting preserves original retrieval order
        # when two documents receive identical scores.
        ranked_indices = np.argsort(
            -scores,
            kind="stable",
        )

        # ----------------------------------------------------
        # STEP 6: Select final documents
        # ----------------------------------------------------

        reranked_documents = []

        for index in ranked_indices[:result_limit]:

            document = candidates[int(index)]

            # Preserve existing metadata.
            document.metadata = dict(document.metadata or {})

            document.metadata["rerank_score"] = float(scores[index])

            reranked_documents.append(document)

        logger.info(
            "Reranking completed | " "Candidates: %d | Selected: %d",
            len(candidates),
            len(reranked_documents),
        )

        return reranked_documents

    except Exception:

        logger.exception(
            "Cross-Encoder reranking failed. " "Returning original retrieval results."
        )

        # RAG remains functional if reranking fails.
        return candidates[:result_limit]
