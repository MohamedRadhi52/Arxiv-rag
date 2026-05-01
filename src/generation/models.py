# Types de sortie du générateur RAG.
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from src.retrieval.models import RetrievalResult


class Citation(BaseModel):
    # Citation numérotée, fournie au LLM puis affichée dans l'interface.

    number: int = Field(..., description="Numéro affiché, par exemple 1 pour [1]")
    chunk_id: str
    arxiv_id: str
    paper_title: str
    paper_authors: list[str]
    section: str
    abs_url: str
    pdf_url: str
    text: str = Field(..., description="Extrait de texte montré au LLM")
    score: float = 0.0

    @property
    def short_authors(self) -> str:
        if not self.paper_authors:
            return "Anonymous"
        if len(self.paper_authors) == 1:
            return self.paper_authors[0]
        return f"{self.paper_authors[0]} et al."

    @classmethod
    def from_retrieval_result(cls, number: int, r: RetrievalResult) -> "Citation":
        meta = r.metadata
        # paper_authors est stocké sous forme 'A; B; C' dans Chroma.
        authors_raw = meta.get("paper_authors", "")
        authors = (
            [a.strip() for a in authors_raw.split(";") if a.strip()]
            if isinstance(authors_raw, str) else list(authors_raw)
        )
        return cls(
            number=number,
            chunk_id=r.chunk_id,
            arxiv_id=meta.get("arxiv_id", ""),
            paper_title=meta.get("paper_title", ""),
            paper_authors=authors,
            section=meta.get("section", ""),
            abs_url=meta.get("paper_abs_url", ""),
            pdf_url=meta.get("paper_pdf_url", ""),
            text=r.text,
            score=r.score,
        )


class RAGAnswer(BaseModel):
    # Sortie complète d'un appel RAG : réponse, citations et télémétrie.

    question: str
    answer: str = Field(..., description="Sortie brute du LLM, avec [1], [2], etc.")
    answer_with_links: str = Field(
        ...,
        description="Réponse avec les citations [n] remplacées par des liens Markdown",
    )
    citations: list[Citation]
    used_citation_numbers: list[int] = Field(
        default_factory=list,
        description="Numéros réellement cités dans la réponse",
    )

    latency_ms: float = 0.0
    config: str = Field(default="hybrid_rerank")
    domain: Optional[str] = None
    no_answer: bool = Field(
        default=False,
        description="True si le LLM indique que le contexte ne suffit pas",
    )

    @property
    def used_citations(self) -> list[Citation]:
        used_set = set(self.used_citation_numbers)
        return [c for c in self.citations if c.number in used_set]
