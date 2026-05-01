# Modèles Pydantic pour les articles arXiv ingérés.
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class Paper(BaseModel):
    # Un article arXiv avec ses métadonnées.

    arxiv_id: str = Field(..., description="Identifiant arXiv, ex. '2401.12345v1'")
    title: str
    authors: list[str]
    abstract: str
    published: datetime
    updated: datetime
    pdf_url: str
    abs_url: str
    primary_category: str
    categories: list[str]

    local_pdf_path: Optional[str] = None
    ingested_domain: Optional[str] = None

    @property
    def safe_id(self) -> str:
        # Identifiant utilisable comme nom de fichier.
        return self.arxiv_id.replace("/", "_")

    @property
    def short_authors(self) -> str:
        if not self.authors:
            return "Anonymous"
        if len(self.authors) == 1:
            return self.authors[0]
        return f"{self.authors[0]} et al."

    def __str__(self) -> str:
        return f"[{self.arxiv_id}] {self.title} - {self.short_authors}"
