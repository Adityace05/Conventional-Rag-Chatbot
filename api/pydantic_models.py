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

DocumentStatus = Literal[
    "processing",
    "completed",
    "failed",
]


# ============================================================
# 3. CHAT REQUEST MODEL
# ============================================================


class QueryInput(BaseModel):
    """
    Validates incoming conversational RAG requests.
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Question asked by the user.",
        examples=["What are the main findings in this document?"],
    )

    session_id: Optional[str] = Field(
        default=None,
        min_length=1,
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

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:

        if not value:
            raise ValueError("Question cannot be empty or contain only whitespace.")

        return value

    @field_validator("session_id")
    @classmethod
    def validate_session_id(
        cls,
        value: Optional[str],
    ) -> Optional[str]:

        if value is None:
            return None

        value = value.strip()

        if not value:
            return None

        return value

    @field_validator("metadata_filter")
    @classmethod
    def validate_metadata_filter(
        cls,
        value: Optional[dict[str, Any]],
    ) -> Optional[dict[str, Any]]:

        if value is None:
            return None

        if not value:
            raise ValueError("Metadata filter cannot be an empty dictionary.")

        return value


# ============================================================
# 4. SOURCE INFORMATION MODEL
# ============================================================


class SourceInfo(BaseModel):
    """
    Represents a document chunk used as answer context.
    """

    filename: str = Field(
        ...,
        min_length=1,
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
        str_strip_whitespace=True,
        extra="ignore",
    )

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:

        if not value:
            raise ValueError("Source filename cannot be empty.")

        return value


# ============================================================
# 5. CHAT RESPONSE MODEL
# ============================================================


class QueryResponse(BaseModel):
    """
    Standard response returned by the chat endpoint.
    """

    answer: str = Field(
        ...,
        min_length=1,
        description="Generated answer.",
    )

    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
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

    retrieval_strategy: Optional[RetrievalStrategy] = Field(
        default=None,
        description="Retrieval strategy used for this request.",
    )

    model_config = ConfigDict(
        extra="ignore",
    )


# ============================================================
# 6. DOCUMENT INFORMATION MODEL
# ============================================================


class DocumentInfo(BaseModel):
    """
    Represents an uploaded document and its indexing status.
    """

    id: int = Field(
        ...,
        gt=0,
        description="Unique document ID.",
    )

    filename: str = Field(
        ...,
        min_length=1,
        description="Original uploaded filename.",
    )

    upload_timestamp: datetime = Field(
        ...,
        description="Document upload timestamp.",
    )

    status: Optional[DocumentStatus] = Field(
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
        str_strip_whitespace=True,
        extra="ignore",
    )


# ============================================================
# 7. DOCUMENT DELETION REQUEST
# ============================================================


class DeleteFileRequest(BaseModel):
    """
    Validates document deletion requests.
    """

    file_id: int = Field(
        ...,
        gt=0,
        description="ID of the document to delete.",
        examples=[1],
    )

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )


# ============================================================
# 8. DOCUMENT UPLOAD RESPONSE
# ============================================================


class DocumentUploadResponse(BaseModel):
    """
    Response returned after document indexing.
    """

    message: str = Field(
        ...,
        min_length=1,
        description="Upload operation result message.",
    )

    file_id: int = Field(
        ...,
        gt=0,
        description="Unique ID assigned to the uploaded document.",
    )

    filename: str = Field(
        ...,
        min_length=1,
        description="Original uploaded filename.",
    )

    status: Literal["completed"] = Field(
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
    """
    Standardized API error response.
    """

    detail: str = Field(
        ...,
        min_length=1,
        description="Description of the error.",
    )

    error_code: Optional[str] = Field(
        default=None,
        description="Optional machine-readable error code.",
    )
