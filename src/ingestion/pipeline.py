# Pipeline d'ingestion: récupérer arXiv, télécharger les PDF, persister les métadonnées.
#
# CLI:
#     python -m src.ingestion.pipeline --domain "Computer Vision" --num 10
#     python -m src.ingestion.pipeline --domain "Reinforcement Learning" --num 5 --force
import argparse
import logging
import sys

from src.config import ARXIV_DOMAINS, PROJECT_ROOT, settings
from src.ingestion.arxiv_client import fetch_papers
from src.ingestion.metadata_store import MetadataStore
from src.ingestion.models import Paper
from src.ingestion.pdf_downloader import download_papers

logger = logging.getLogger(__name__)

METADATA_PATH = PROJECT_ROOT / "data" / "metadata.json"


def ingest(
    domain: str,
    num_papers: int,
    force_redownload: bool = False,
) -> list[Paper]:
    # Lance le pipeline complet d'ingestion pour un domaine.
    #
    #     Étapes:
    #         1. Charger les métadonnées existantes (pour ignorer les articles déjà ingérés).
    #         2. Chercher sur arXiv les `num_papers` derniers articles du `domain`.
    #         3. Télécharger les PDF manquants dans `data/raw_pdfs/`.
    #         4. Persister les métadonnées mises à jour dans `data/metadata.json`.
    #
    #     Renvoie les articles nouvellement ingérés pendant cette exécution.
    #
    store = MetadataStore(METADATA_PATH)
    print(f"Stock existant : {len(store)} articles")

    print(f"\nRécupération des {num_papers} derniers articles dans '{domain}'...")
    fetched = fetch_papers(domain, num_papers)
    print(f"  {len(fetched)} articles trouvés sur arXiv")

    if force_redownload:
        new_papers = fetched
    else:
        new_papers = [p for p in fetched if not store.exists(p.arxiv_id)]
        skipped = len(fetched) - len(new_papers)
        if skipped:
            print(f"  {skipped} déjà en cache, ignorés")

    if not new_papers:
        print("\nRien à ingérer, le stock est à jour.")
        return []

    print(f"\nTéléchargement de {len(new_papers)} PDF vers {settings.pdf_dir}...")
    succeeded = download_papers(new_papers, settings.pdf_dir, force=force_redownload)

    store.add_many(succeeded)
    store.save()

    failed = len(new_papers) - len(succeeded)
    suffix = f" ({failed} échecs)" if failed else ""
    print(f"\n{len(succeeded)} nouveaux articles ingérés{suffix}")
    print(f"  Stock total  : {len(store)} articles")
    print(f"  Métadonnées  : {METADATA_PATH}")

    return succeeded


def main():
    parser = argparse.ArgumentParser(
        description="Récupère des articles arXiv, télécharge les PDF et persiste les métadonnées.",
    )
    parser.add_argument(
        "--domain",
        required=True,
        choices=list(ARXIV_DOMAINS.keys()),
    )
    parser.add_argument(
        "--num",
        type=int,
        default=settings.default_num_papers,
        help=f"Nombre d'articles (défaut : {settings.default_num_papers}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force le re-téléchargement même si un article est déjà en cache.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        ingest(args.domain, args.num, force_redownload=args.force)
    except KeyboardInterrupt:
        print("\nInterrompu.")
        sys.exit(130)
    except Exception as e:
        logger.exception("Échec de l'ingestion : %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
