import logging
import os
import threading
from typing import List, Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

load_dotenv()

logger = logging.getLogger(__name__)

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)

RERANKER_TOP_N = int(os.getenv("RERANKER_TOP_N", "20"))
RERANKER_TOP_K = int(os.getenv("RERANKER_TOP_K", "5"))

_model = None
_model_lock = threading.Lock()


def get_reranker() -> CrossEncoder:
    global _model

    if _model is None:
        with _model_lock:
            if _model is None:
                logger.info(
                    "Loading reranker model: %s",
                    RERANKER_MODEL,
                )

                _model = CrossEncoder(RERANKER_MODEL)

                logger.info("Reranker model loaded successfully.")

    return _model


def rerank_documents(
    query: str,
    documents: List[Document],
    top_n: Optional[int] = None,
    top_k: Optional[int] = None,
) -> List[Document]:

    if not query or not query.strip():
        return documents[: top_k or RERANKER_TOP_K]

    if not documents:
        return []

    candidate_limit = top_n or RERANKER_TOP_N
    result_limit = top_k or RERANKER_TOP_K

    candidates = documents[:candidate_limit]

    if len(candidates) <= 1:
        return candidates[:result_limit]

    try:
        reranker = get_reranker()

        pairs = [(query, document.page_content) for document in candidates]

        scores = reranker.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False,
        )

        ranked_documents = sorted(
            zip(candidates, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        reranked = []

        for document, score in ranked_documents[:result_limit]:
            document.metadata["rerank_score"] = float(score)
            reranked.append(document)

        logger.info(
            "Reranking completed | Candidates: %d | Selected: %d",
            len(candidates),
            len(reranked),
        )

        return reranked

    except Exception:
        logger.exception("Reranking failed. Returning original retrieval results.")

        return candidates[:result_limit]
