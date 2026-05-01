# Type de résultat renvoyé par le pipeline de recherche.
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class RetrievalResult(BaseModel):
    # Un passage renvoyé par le retriever, avec provenance et scores.
    #
    #     `score` est le score utilisé pour le tri. Les scores par source sont gardés
    #     pour le debug et l'affichage transparent dans l'interface.
    #

    chunk_id: str
    text: str
    metadata: dict[str, Any]

    score: float = 0.0

    semantic_score: Optional[float] = Field(
        default=None,
        description="Similarité cosinus depuis Chroma, dans [0, 1]",
    )
    bm25_score: Optional[float] = Field(
        default=None,
        description="Score BM25 brut, non borné et parfois négatif",
    )
    rerank_score: Optional[float] = Field(
        default=None,
        description="Score CrossEncoder normalisé par sigmoïde dans [0, 1]",
    )

    semantic_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    rerank_rank: Optional[int] = None

    sources: list[str] = Field(default_factory=list)

    @property
    def arxiv_id(self) -> str:
        return self.metadata.get("arxiv_id", "")

    @property
    def paper_title(self) -> str:
        return self.metadata.get("paper_title", "")

    @property
    def section(self) -> str:
        return self.metadata.get("section", "")

    @property
    def paper_abs_url(self) -> str:
        return self.metadata.get("paper_abs_url", "")

    @property
    def paper_pdf_url(self) -> str:
        return self.metadata.get("paper_pdf_url", "")
