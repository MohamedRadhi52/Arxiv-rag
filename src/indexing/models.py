# Modèle Pydantic d'un passage prêt à être indexé.
from pydantic import BaseModel, Field


class Chunk(BaseModel):
    # Passage de texte issu d'un article, avec les métadonnées de l'article.
    #
    #     Répliquer les métadonnées sur chaque passage évite les jointures au moment
    #     de la recherche et simplifie l'affichage des citations.
    #

    chunk_id: str = Field(..., description="Identifiant unique, ex. '2401.12345v1_0007'")
    text: str
    section: str = Field(..., description="Nom canonique de section (Abstract, Method, ...)")
    chunk_index: int = Field(..., description="Position du passage dans l'article")

    arxiv_id: str
    paper_title: str
    paper_authors: list[str]
    paper_pdf_url: str
    paper_abs_url: str
    paper_published: str = Field(..., description="Date ISO")
    paper_primary_category: str
    paper_ingested_domain: str | None = Field(
        default=None,
        description="Domaine choisi à l'ingestion, utilisé pour le filtrage",
    )

    @property
    def short_authors(self) -> str:
        if not self.paper_authors:
            return "Anonymous"
        if len(self.paper_authors) == 1:
            return self.paper_authors[0]
        return f"{self.paper_authors[0]} et al."

    def to_chroma_metadata(self) -> dict:
        # Renvoie des métadonnées compatibles Chroma (valeurs scalaires uniquement).
        return {
            "chunk_id": self.chunk_id,
            "section": self.section,
            "chunk_index": self.chunk_index,
            "arxiv_id": self.arxiv_id,
            "paper_title": self.paper_title,
            # Chroma n'accepte pas les listes, donc les auteurs sont joints avec '; '.
            "paper_authors": "; ".join(self.paper_authors),
            "paper_pdf_url": self.paper_pdf_url,
            "paper_abs_url": self.paper_abs_url,
            "paper_published": self.paper_published,
            "paper_primary_category": self.paper_primary_category,
            "paper_ingested_domain": self.paper_ingested_domain or "",
        }
