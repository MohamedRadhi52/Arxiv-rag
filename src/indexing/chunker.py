# Découpage du texte en passages, en respectant les sections.
#
# Chaque section est découpée séparément avec RecursiveCharacterTextSplitter, qui
# privilégie les limites naturelles (paragraphe, ligne, phrase) avant de couper
# plus brutalement si nécessaire.
import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings
from src.indexing.models import Chunk
from src.ingestion.models import Paper

logger = logging.getLogger(__name__)


def _build_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
        length_function=len,
    )


def chunk_paper(
    paper: Paper,
    sections: list[tuple[str, str]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    # Produit les passages d'un article à partir des sections détectées.
    #
    #     Les passages sont numérotés globalement pour garder un ordre stable.
    #
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    splitter = _build_splitter(chunk_size, chunk_overlap)

    chunks: list[Chunk] = []
    global_idx = 0

    for section_name, section_text in sections:
        if not section_text.strip():
            continue

        for piece in splitter.split_text(section_text):
            piece = piece.strip()
            # Ignore les fragments trop courts pour être utiles.
            if len(piece) < 50:
                continue

            chunk = Chunk(
                chunk_id=f"{paper.safe_id}_{global_idx:04d}",
                text=piece,
                section=section_name,
                chunk_index=global_idx,
                arxiv_id=paper.arxiv_id,
                paper_title=paper.title,
                paper_authors=paper.authors,
                paper_pdf_url=paper.pdf_url,
                paper_abs_url=paper.abs_url,
                paper_published=paper.published.isoformat(),
                paper_primary_category=paper.primary_category,
                paper_ingested_domain=paper.ingested_domain,
            )
            chunks.append(chunk)
            global_idx += 1

    logger.info(
        "Article %s -> %d passages sur %d sections",
        paper.safe_id, len(chunks), len(sections),
    )
    return chunks
