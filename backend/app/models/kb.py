"""Help-doc and past-resolution chunks for RAG."""

from pgvector.sqlalchemy import Vector
from sqlalchemy import Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.models.common import CreatedAtMixin, UUIDPrimaryKeyMixin

# Matches Amazon Titan Text Embeddings v2. Changing it needs a migration and re-embedding.
EMBEDDING_DIMENSIONS = 1024


class KbChunk(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "kb_chunks"
    __table_args__ = (
        Index(
            "ix_kb_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    source: Mapped[str] = mapped_column(String(300))
    text: Mapped[str] = mapped_column(Text)
    # NULL until the embedding job has processed the chunk; retrieval must skip NULL rows.
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIMENSIONS))
