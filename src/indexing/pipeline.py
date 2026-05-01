# Pipeline d'indexation: PDF -> texte -> sections -> passages -> ChromaDB.
#
# CLI:
#     python -m src.indexing.pipeline                          # tous les articles
#     python -m src.indexing.pipeline --domain "Natural Language Processing"
#     python -m src.indexing.pipeline --no-cache               # force le re-parsing PDF
#     python -m src.indexing.pipeline --chunks-only            # phase 2 seule (debug)
#     python -m src.indexing.pipeline --reset                  # vide la collection
import argparse
import logging
import sys
from collections import Counter

from src.config import ARXIV_DOMAINS
from src.indexing.chunker import chunk_paper
from src.indexing.models import Chunk
from src.indexing.pdf_parser import parse_paper
from src.indexing.section_detector import detect_sections
from src.indexing.vector_store import ChromaStore
from src.ingestion.metadata_store import MetadataStore
from src.ingestion.models import Paper
from src.ingestion.pipeline import METADATA_PATH

logger = logging.getLogger(__name__)


def chunk_single_paper(paper: Paper, use_cache: bool = True) -> list[Chunk]:
    text = parse_paper(paper, use_cache=use_cache)
    sections = detect_sections(text)
    return chunk_paper(paper, sections)


def build_chunks(domain: str | None = None, use_cache: bool = True) -> list[Chunk]:
    store = MetadataStore(METADATA_PATH)
    if len(store) == 0:
        print("Aucun article dans le stock de métadonnées. Lancez d'abord l'ingestion.")
        return []

    papers = store.list_by_domain(domain) if domain else store.list_all()
    if not papers:
        print(f"Aucun article pour le domaine '{domain}'.")
        return []

    suffix = f" (domaine : {domain})" if domain else ""
    print(f"Traitement de {len(papers)} articles{suffix}")

    all_chunks: list[Chunk] = []
    failures: list[str] = []

    for i, paper in enumerate(papers, 1):
        try:
            print(f"\n[{i}/{len(papers)}] {paper.arxiv_id} - {paper.title[:70]}...")
            chunks = chunk_single_paper(paper, use_cache=use_cache)
            all_chunks.extend(chunks)
            print(f"  {len(chunks)} passages")
        except Exception as e:
            logger.exception("Échec sur %s : %s", paper.arxiv_id, e)
            failures.append(paper.arxiv_id)

    print("\n" + "-" * 60)
    print(f"{len(all_chunks)} passages générés")
    if failures:
        print(f"{len(failures)} échecs : {failures}")
    section_counts = Counter(c.section for c in all_chunks)
    print("Sections détectées :")
    for section, count in section_counts.most_common():
        print(f"  {section:<20} {count:>5} passages")

    return all_chunks


def index_chunks(chunks: list[Chunk], reset: bool = False) -> int:
    if not chunks:
        print("Rien à indexer.")
        return 0

    print("\n" + "-" * 60)
    print("Indexation dans ChromaDB (chargement du modèle d'embedding au premier lancement)...")

    store = ChromaStore()
    if reset:
        print("Réinitialisation de la collection demandée...")
        store.reset()

    print(f"Embedding et upsert de {len(chunks)} passages...")
    n = store.add_chunks(chunks)
    print(f"\n{n} passages indexés")
    print(f"  Total collection : {store.count()} passages")
    print(f"  Persisté dans    : {store.persist_dir}")
    return n


def run(
    domain: str | None = None,
    use_cache: bool = True,
    chunks_only: bool = False,
    reset: bool = False,
) -> None:
    chunks = build_chunks(domain=domain, use_cache=use_cache)
    if not chunks_only:
        index_chunks(chunks, reset=reset)


def main():
    parser = argparse.ArgumentParser(
        description="Parse les PDF, les découpe et les indexe dans ChromaDB.",
    )
    parser.add_argument(
        "--domain",
        choices=list(ARXIV_DOMAINS.keys()),
        default=None,
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force le re-parsing des PDF même si un fichier de cache existe.",
    )
    parser.add_argument(
        "--chunks-only",
        action="store_true",
        help="Lance uniquement le découpage, sans indexation.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Vide la collection Chroma avant l'indexation.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        run(
            domain=args.domain,
            use_cache=not args.no_cache,
            chunks_only=args.chunks_only,
            reset=args.reset,
        )
    except KeyboardInterrupt:
        print("\nInterrompu.")
        sys.exit(130)
    except Exception as e:
        logger.exception("Échec : %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
