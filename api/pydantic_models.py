from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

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
        description="Question asked by the user.",
        examples=["What are the main findings in this document?"],
    )

    session_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description=(
            "Existing conversation session ID. " "Leave empty to create a new session."
        ),
    )

    model: ModelName = Field(
        default=ModelName.GEMINI_2_5_FLASH,
        description="LLM used to generate the response.",
    )

    retrieval_strategy: RetrievalStrategy = Field(
        default="mmr",
        description="Strategy used to retrieve relevant chunks.",
    )

    top_k: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Number of document chunks returned.",
    )

    metadata_filter: Optional[dict[str, Any]] = Field(
        default=None,
        description="Optional ChromaDB metadata filter.",
    )

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value):
        if value is not None and not value.strip():
            return None

        return value


# ============================================================
# 4. SOURCE INFORMATION MODEL
# ============================================================


class SourceInfo(BaseModel):

    filename: str = Field(
        ...,
        description="Name of the source document.",
    )

    page: Optional[int] = Field(
        default=None,
        ge=1,
        description="One-based source page number.",
    )

    chunk_index: Optional[int] = Field(
        default=None,
        ge=0,
        description="Index of the retrieved chunk.",
    )

    content: str = Field(
        ...,
        description="Text content of the retrieved chunk.",
    )

    model_config = ConfigDict(
        extra="ignore",
    )


# ============================================================
# 5. CHAT RESPONSE MODEL
# ============================================================


class QueryResponse(BaseModel):

    answer: str = Field(
        ...,
        description="Generated answer.",
    )

    session_id: str = Field(
        ...,
        description="Conversation session identifier.",
    )

    model: ModelName = Field(
        ...,
        description="Model used to generate the answer.",
    )

    sources: list[SourceInfo] = Field(
        default_factory=list,
        description="Source chunks used to generate the answer.",
    )

    retrieved_chunks: int = Field(
        default=0,
        ge=0,
        description="Number of chunks retrieved.",
    )

    model_config = ConfigDict(
        extra="ignore",
    )


# ============================================================
# 6. DOCUMENT INFORMATION MODEL
# ============================================================


class DocumentInfo(BaseModel):

    id: int = Field(
        ...,
        gt=0,
        description="Unique document ID.",
    )

    filename: str = Field(
        ...,
        description="Original uploaded filename.",
    )

    upload_timestamp: datetime = Field(
        ...,
        description="Document upload timestamp.",
    )

    status: Optional[str] = Field(
        default=None,
        description="Document indexing status.",
    )

    total_chunks: Optional[int] = Field(
        default=None,
        ge=0,
        description="Number of indexed chunks.",
    )

    file_size: Optional[int] = Field(
        default=None,
        ge=0,
        description="Document size in bytes.",
    )

    model_config = ConfigDict(
        extra="ignore",
    )


# ============================================================
# 7. DOCUMENT DELETION REQUEST
# ============================================================


class DeleteFileRequest(BaseModel):

    file_id: int = Field(
        ...,
        gt=0,
        description="ID of the document to delete.",
        examples=[1],
    )

    model_config = ConfigDict(
        extra="forbid",
    )


# ============================================================
# 8. DOCUMENT UPLOAD RESPONSE
# ============================================================


class DocumentUploadResponse(BaseModel):

    message: str = Field(
        ...,
        description="Upload operation result message.",
    )

    file_id: int = Field(
        ...,
        gt=0,
        description="Unique ID assigned to the uploaded document.",
    )

    filename: str = Field(
        ...,
        description="Original uploaded filename.",
    )

    status: str = Field(
        ...,
        description="Document indexing status.",
    )

    total_chunks: Optional[int] = Field(
        default=None,
        ge=0,
        description="Number of chunks created during indexing.",
    )


# ============================================================
# 9. GENERIC API ERROR RESPONSE
# ============================================================


class ErrorResponse(BaseModel):

    detail: str = Field(
        ...,
        description="Description of the error.",
    )

    error_code: Optional[str] = Field(
        default=None,
        description="Optional machine-readable error code.",
    )
