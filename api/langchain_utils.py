import logging
import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)

from .chroma_utils import vectorstore
from .reranker import rerank_documents

# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

logger = logging.getLogger(__name__)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "gemini-2.5-flash",
)

RETRIEVAL_STRATEGY = os.getenv(
    "RETRIEVAL_STRATEGY",
    "mmr",
)

TOP_K = int(os.getenv("TOP_K", "8"))
FETCH_K = int(os.getenv("FETCH_K", "20"))

LAMBDA_MULT = float(os.getenv("LAMBDA_MULT", "0.5"))

SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.5"))

RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() == "true"

RERANKER_TOP_N = int(os.getenv("RERANKER_TOP_N", "20"))

HYBRID_SEMANTIC_WEIGHT = float(os.getenv("HYBRID_SEMANTIC_WEIGHT", "0.5"))

HYBRID_BM25_WEIGHT = float(os.getenv("HYBRID_BM25_WEIGHT", "0.5"))

RRF_K = int(os.getenv("RRF_K", "60"))

SUPPORTED_RETRIEVAL_STRATEGIES = {
    "similarity",
    "mmr",
    "similarity_score_threshold",
    "hybrid",
}


# ============================================================
# 2. CONFIGURATION VALIDATION
# ============================================================

if not GOOGLE_API_KEY:
    raise EnvironmentError("GOOGLE_API_KEY is missing. Configure it in your .env file.")

if TOP_K <= 0 or FETCH_K <= 0:
    raise ValueError("TOP_K and FETCH_K must be positive.")

if RERANKER_TOP_N <= 0:
    raise ValueError("RERANKER_TOP_N must be positive.")

if RRF_K <= 0:
    raise ValueError("RRF_K must be positive.")

if not 0 <= LAMBDA_MULT <= 1:
    raise ValueError("LAMBDA_MULT must be between 0 and 1.")

if not 0 <= SIMILARITY_THRESHOLD <= 1:
    raise ValueError("SIMILARITY_THRESHOLD must be between 0 and 1.")

if HYBRID_SEMANTIC_WEIGHT < 0 or HYBRID_BM25_WEIGHT < 0:
    raise ValueError("Hybrid weights cannot be negative.")

if HYBRID_SEMANTIC_WEIGHT + HYBRID_BM25_WEIGHT <= 0:
    raise ValueError("At least one hybrid retrieval weight must be positive.")

if RETRIEVAL_STRATEGY not in SUPPORTED_RETRIEVAL_STRATEGIES:
    raise ValueError(f"Unsupported retrieval strategy: {RETRIEVAL_STRATEGY}")


# ============================================================
# 3. GEMINI MODEL
# ============================================================


def get_llm(model: Optional[str] = None):
    """Initialize the configured Gemini chat model."""

    selected_model = model or LLM_MODEL

    if not selected_model.startswith("gemini-"):
        logger.warning(
            "Unsupported model '%s'. Falling back to '%s'.",
            selected_model,
            LLM_MODEL,
        )
        selected_model = LLM_MODEL

    return ChatGoogleGenerativeAI(
        model=selected_model,
        google_api_key=GOOGLE_API_KEY,
        max_retries=3,
    )


# ============================================================
# 4. METADATA FILTER VALIDATION
# ============================================================


def normalize_metadata_filter(
    metadata_filter: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Normalize optional ChromaDB metadata filters."""

    if metadata_filter is None:
        return None

    if not isinstance(metadata_filter, dict):
        raise ValueError("Metadata filter must be a dictionary.")

    cleaned_filter = {
        key: value
        for key, value in metadata_filter.items()
        if value is not None and value != {}
    }

    return cleaned_filter or None


# ============================================================
# 5. DOCUMENT RETRIEVAL
# ============================================================


def get_retriever(
    strategy: Optional[str] = None,
    top_k: Optional[int] = None,
    metadata_filter: Optional[dict] = None,
):
    """Create a ChromaDB retriever for the selected strategy."""

    strategy = strategy or RETRIEVAL_STRATEGY
    k = top_k if top_k is not None else TOP_K

    if strategy not in SUPPORTED_RETRIEVAL_STRATEGIES:
        raise ValueError(f"Unsupported retrieval strategy: {strategy}")

    if strategy == "hybrid":
        raise ValueError("Hybrid retrieval is handled by hybrid_search().")

    if k <= 0:
        raise ValueError("top_k must be positive.")

    clean_filter = normalize_metadata_filter(metadata_filter)

    search_kwargs = {"k": k}

    if clean_filter:
        search_kwargs["filter"] = clean_filter

    if strategy == "similarity":
        return vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs=search_kwargs,
        )

    if strategy == "mmr":
        search_kwargs.update(
            {
                "fetch_k": max(FETCH_K, k),
                "lambda_mult": LAMBDA_MULT,
            }
        )

        return vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs=search_kwargs,
        )

    if strategy == "similarity_score_threshold":
        search_kwargs["score_threshold"] = SIMILARITY_THRESHOLD

        return vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs=search_kwargs,
        )

    raise ValueError(f"Unsupported retrieval strategy: {strategy}")


# ============================================================
# 6. HYBRID RETRIEVAL
# ============================================================


def tokenize_text(text: str) -> List[str]:
    """Tokenize text for BM25 keyword retrieval."""

    return re.findall(
        r"\b[a-zA-Z0-9_]+\b",
        text.lower(),
    )


def get_document_identifier(document: Document):
    """Create a stable identifier for a retrieved document chunk."""

    metadata = document.metadata

    return (
        metadata.get("file_id"),
        metadata.get("chunk_index"),
        metadata.get("source"),
        metadata.get("page"),
        document.page_content,
    )


def reciprocal_rank_fusion(
    semantic_results: List[Document],
    keyword_results: List[Document],
    limit: int,
) -> List[Document]:
    """
    Combine semantic and keyword rankings using
    weighted Reciprocal Rank Fusion.
    """

    scores = {}
    documents = {}

    result_lists = [
        (semantic_results, HYBRID_SEMANTIC_WEIGHT),
        (keyword_results, HYBRID_BM25_WEIGHT),
    ]

    for result_list, weight in result_lists:

        for rank, document in enumerate(result_list, start=1):

            identifier = get_document_identifier(document)

            scores[identifier] = scores.get(identifier, 0.0) + weight / (RRF_K + rank)

            documents[identifier] = document

    ranked_identifiers = sorted(
        scores,
        key=lambda identifier: scores[identifier],
        reverse=True,
    )

    return [documents[identifier] for identifier in ranked_identifiers[:limit]]


def hybrid_search(
    query: str,
    top_k: int,
    metadata_filter: Optional[dict] = None,
) -> List[Document]:
    """
    Perform semantic and BM25 retrieval, then combine
    both rankings using Reciprocal Rank Fusion.

    Note: BM25 currently builds its corpus from the stored
    ChromaDB collection. This is suitable for smaller
    collections but may require a dedicated sparse index
    as the document collection grows.
    """

    if not query or not query.strip():
        return []

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    logger.info("Starting hybrid retrieval.")

    clean_filter = normalize_metadata_filter(metadata_filter)

    # Semantic retrieval.
    semantic_results = vectorstore.similarity_search(
        query,
        k=top_k,
        filter=clean_filter,
    )

    # Retrieve stored document text and metadata for BM25.
    collection_kwargs = {
        "include": ["documents", "metadatas"],
    }

    if clean_filter:
        collection_kwargs["where"] = clean_filter

    collection_data = vectorstore.get(**collection_kwargs)

    documents = collection_data.get("documents") or []
    metadatas = collection_data.get("metadatas") or []

    if not documents:
        logger.info("No documents available for BM25 retrieval.")
        return semantic_results[:top_k]

    corpus = [tokenize_text(document or "") for document in documents]

    valid_indices = [index for index, tokens in enumerate(corpus) if tokens]

    if not valid_indices:
        return semantic_results[:top_k]

    filtered_corpus = [corpus[index] for index in valid_indices]

    tokenized_query = tokenize_text(query)

    if not tokenized_query:
        return semantic_results[:top_k]

    # BM25 keyword retrieval.
    bm25 = BM25Okapi(filtered_corpus)

    bm25_scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(bm25_scores)),
        key=lambda index: bm25_scores[index],
        reverse=True,
    )

    keyword_results = []

    for ranked_index in ranked_indices[:top_k]:

        original_index = valid_indices[ranked_index]

        document = Document(
            page_content=documents[original_index],
            metadata=metadatas[original_index] or {},
        )

        keyword_results.append(document)

    # Combine both retrieval rankings.
    fused_results = reciprocal_rank_fusion(
        semantic_results=semantic_results,
        keyword_results=keyword_results,
        limit=top_k,
    )

    logger.info(
        "Hybrid retrieval completed | Semantic: %d | " "Keyword: %d | Fused: %d",
        len(semantic_results),
        len(keyword_results),
        len(fused_results),
    )

    return fused_results


# ============================================================
# 7. CONVERSATION HISTORY
# ============================================================


def convert_chat_history(chat_history) -> List:
    """Convert stored conversation messages into LangChain messages."""

    converted_history = []

    for message in chat_history:

        if isinstance(message, dict):

            role = message.get("role")
            content = message.get("content", "")

            if not content:
                continue

            if role in ("human", "user"):
                converted_history.append(HumanMessage(content=content))

            elif role in ("ai", "assistant"):
                converted_history.append(AIMessage(content=content))

        else:
            converted_history.append(message)

    return converted_history


# ============================================================
# 8. QUERY REWRITING PROMPT
# ============================================================

CONTEXTUALIZE_Q_SYSTEM_PROMPT = """
You reformulate user questions for document retrieval.

Given the previous conversation and the latest user question,
rewrite the latest question into a standalone question.

Instructions:

1. Resolve references to earlier messages.
2. Use conversation history only when necessary.
3. Preserve the user's original intent.
4. Do not answer the question.
5. Do not introduce unsupported facts.
6. If the question is already standalone, return it unchanged.

Return only the reformulated question.
"""


contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", CONTEXTUALIZE_Q_SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ]
)


# ============================================================
# 9. RAG GENERATION PROMPT
# ============================================================

QA_SYSTEM_PROMPT = """
You are a document-based AI assistant.

Answer the user's question using the retrieved document context.

RULES:

1. Provide accurate, relevant, and clear answers.
2. Treat retrieved document context as the primary source.
3. Do not invent facts or claim that unsupported information
   came from the uploaded documents.
4. If the context does not contain the answer, clearly state
   that the information was not found in the uploaded documents.
5. Use conversation history to understand follow-up questions.
6. Structure longer answers using headings or bullet points
   when appropriate.
7. Avoid unnecessary repetition.
8. If the retrieved context contains conflicting information,
   mention the conflict instead of silently choosing one version.

Retrieved Context:

{context}
"""


qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", QA_SYSTEM_PROMPT),
        MessagesPlaceholder(
            variable_name="chat_history",
            optional=True,
        ),
        ("human", "{input}"),
    ]
)


# ============================================================
# 10. QUESTION REWRITING CHAIN
# ============================================================


def get_question_rewriter(model: Optional[str] = None):
    """Build the conversational question rewriting chain."""

    llm = get_llm(model)

    return contextualize_q_prompt | llm | StrOutputParser()


# ============================================================
# 11. ANSWER GENERATION CHAIN
# ============================================================


def get_answer_chain(model: Optional[str] = None):
    """Build the document-based answer generation chain."""

    llm = get_llm(model)

    return create_stuff_documents_chain(
        llm,
        qa_prompt,
    )


# ============================================================
# 12. SOURCE EXTRACTION
# ============================================================


def extract_sources(documents: List[Document]) -> List[dict]:
    """Extract unique source metadata from retrieved chunks."""

    sources = []
    seen_sources = set()

    for document in documents:

        metadata = document.metadata or {}

        source = metadata.get("source", "Unknown")
        page = metadata.get("page")
        chunk_index = metadata.get("chunk_index")

        source_identifier = (
            source,
            page,
            chunk_index,
        )

        if source_identifier in seen_sources:
            continue

        seen_sources.add(source_identifier)

        sources.append(
            {
                "filename": source,
                "page": page,
                "chunk_index": chunk_index,
                "content": document.page_content,
            }
        )

    return sources


# ============================================================
# 13. SEQUENTIAL RAG EXECUTION
# ============================================================


def execute_rag(
    question: str,
    chat_history=None,
    model: Optional[str] = None,
    retrieval_strategy: Optional[str] = None,
    top_k: Optional[int] = None,
    metadata_filter: Optional[dict] = None,
) -> Dict[str, Any]:
    """
    Execute the conversational RAG pipeline.

    Pipeline:
        1. Validate input
        2. Convert conversation history
        3. Rewrite follow-up questions
        4. Retrieve candidate chunks
        5. Rerank retrieved chunks
        6. Generate the final answer
        7. Extract source information
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    chat_history = convert_chat_history(chat_history or [])

    clean_filter = normalize_metadata_filter(metadata_filter)

    selected_strategy = retrieval_strategy or RETRIEVAL_STRATEGY

    selected_top_k = top_k if top_k is not None else TOP_K

    if selected_strategy not in SUPPORTED_RETRIEVAL_STRATEGIES:
        raise ValueError(f"Unsupported retrieval strategy: {selected_strategy}")

    if selected_top_k <= 0:
        raise ValueError("top_k must be positive.")

    candidate_count = (
        max(selected_top_k, RERANKER_TOP_N) if RERANK_ENABLED else selected_top_k
    )

    logger.info(
        "RAG execution started | Strategy: %s | "
        "Top K: %d | Candidates: %d | Reranking: %s",
        selected_strategy,
        selected_top_k,
        candidate_count,
        RERANK_ENABLED,
    )

    # --------------------------------------------------------
    # STEP 1: Initialize Gemini
    # --------------------------------------------------------

    llm = get_llm(model)

    # --------------------------------------------------------
    # STEP 2: Rewrite follow-up questions
    # --------------------------------------------------------

    standalone_question = question.strip()

    if chat_history:

        logger.info("Rewriting question using conversation history.")

        question_rewriter = contextualize_q_prompt | llm | StrOutputParser()

        rewritten_question = question_rewriter.invoke(
            {
                "input": standalone_question,
                "chat_history": chat_history,
            }
        ).strip()

        if rewritten_question:
            standalone_question = rewritten_question

    logger.info(
        "Question rewriting completed | Original: %s | " "Rewritten: %s",
        question,
        standalone_question,
    )

    # --------------------------------------------------------
    # STEP 3: Retrieve candidate documents
    # --------------------------------------------------------

    logger.info(
        "Retrieval started | Strategy: %s",
        selected_strategy,
    )

    if selected_strategy == "hybrid":

        retrieved_documents = hybrid_search(
            query=standalone_question,
            top_k=candidate_count,
            metadata_filter=clean_filter,
        )

    else:

        retriever = get_retriever(
            strategy=selected_strategy,
            top_k=candidate_count,
            metadata_filter=clean_filter,
        )

        retrieved_documents = retriever.invoke(standalone_question)

    logger.info(
        "Retrieval completed | Candidate chunks: %d",
        len(retrieved_documents),
    )

    # --------------------------------------------------------
    # STEP 4: Cross-Encoder reranking
    # --------------------------------------------------------

    if RERANK_ENABLED and retrieved_documents:

        logger.info("Cross-Encoder reranking started.")

        retrieved_documents = rerank_documents(
            query=standalone_question,
            documents=retrieved_documents,
            top_n=candidate_count,
            top_k=selected_top_k,
        )

        logger.info(
            "Reranking completed | Selected chunks: %d",
            len(retrieved_documents),
        )

    else:
        retrieved_documents = retrieved_documents[:selected_top_k]

    # --------------------------------------------------------
    # STEP 5: Generate answer
    # --------------------------------------------------------

    logger.info("Answer generation started.")

    answer_chain = create_stuff_documents_chain(
        llm,
        qa_prompt,
    )

    answer = answer_chain.invoke(
        {
            "input": question,
            "chat_history": chat_history,
            "context": retrieved_documents,
        }
    )

    # --------------------------------------------------------
    # STEP 6: Extract source information
    # --------------------------------------------------------

    sources = extract_sources(retrieved_documents)

    # --------------------------------------------------------
    # STEP 7: Return structured response
    # --------------------------------------------------------

    result = {
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": len(retrieved_documents),
        "standalone_question": standalone_question,
    }

    logger.info(
        "RAG execution completed | Retrieved chunks: %d | " "Sources: %d",
        len(retrieved_documents),
        len(sources),
    )

    return result
