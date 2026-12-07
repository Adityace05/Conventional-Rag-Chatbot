from enum import Enum
from datetime import datetime
from typing import Optional, Any, Literal

from pydantic import BaseModel, Field, ConfigDict

# ============================================================
# 1. MODEL CONFIGURATION
# ============================================================


class ModelName(str, Enum):
    GEMINI_2_5_FLASH = "gemini-2.5-flash"


# ============================================================
# 2. RETRIEVAL CONFIGURATION
# ============================================================

RetrievalStrategy = Literal[
    "similarity",
    "mmr",
    "similarity_score_threshold",
    "hybrid",
]


# ============================================================
# 3. CHAT REQUEST MODEL
# ============================================================


class QueryInput(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="User's question",
    )

    session_id: Optional[str] = Field(
        default=None,
        description="Conversation session identifier",
    )

    model: ModelName = Field(
        default=ModelName.GEMINI_2_5_FLASH,
        description="Gemini model used for generation",
    )

    retrieval_strategy: RetrievalStrategy = Field(
        default="mmr",
        description="Document retrieval strategy",
    )

    top_k: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve",
    )

    metadata_filter: Optional[dict[str, Any]] = Field(
        default=None,
        description="Optional ChromaDB metadata filter",
    )

    model_config = ConfigDict(str_strip_whitespace=True)


# ============================================================
# 4. SOURCE INFORMATION MODEL
# ============================================================


class SourceInfo(BaseModel):
    filename: str
    page: Optional[int] = None
    chunk_index: Optional[int] = None
    content: str


# ============================================================
# 5. CHAT RESPONSE MODEL
# ============================================================


class QueryResponse(BaseModel):
    answer: str
    session_id: str
    model: ModelName

    sources: list[SourceInfo] = Field(default_factory=list)

    retrieved_chunks: int = Field(
        default=0,
        ge=0,
    )


# ============================================================
# 6. DOCUMENT INFORMATION MODEL
# ============================================================


class DocumentInfo(BaseModel):
    id: int
    filename: str
    upload_timestamp: datetime

    status: Optional[str] = None
    total_chunks: Optional[int] = None
    file_size: Optional[int] = None


# ============================================================
# 7. DOCUMENT DELETION REQUEST
# ============================================================


class DeleteFileRequest(BaseModel):
    file_id: int = Field(
        ...,
        gt=0,
        description="ID of the document to delete",
    )


# ============================================================
# 8. DOCUMENT UPLOAD RESPONSE
# ============================================================


class DocumentUploadResponse(BaseModel):
    message: str
    file_id: int
    filename: str
    status: str
    total_chunks: Optional[int] = None


# ============================================================
# 9. GENERIC API ERROR RESPONSE
# ============================================================


class ErrorResponse(BaseModel):
    detail: str
    error_code: Optional[str] = None
