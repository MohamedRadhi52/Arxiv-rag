# Téléchargement des PDF avec cache disque.
import logging
from pathlib import Path

import requests
from tqdm import tqdm

from src.ingestion.models import Paper

logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": "arxiv-rag-assistant/0.1 (research project)"}
DOWNLOAD_TIMEOUT = 60


def download_pdf(paper: Paper, output_dir: Path, force: bool = False) -> Path:
    # Télécharge le PDF d'un article dans `output_dir/{safe_id}.pdf`.
    #
    #     Renvoie le chemin local. Si le fichier existe déjà, le téléchargement est
    #     ignoré sauf si `force=True`.
    #
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{paper.safe_id}.pdf"

    if target.exists() and not force:
        logger.debug("Cache trouvé pour %s", paper.safe_id)
        paper.local_pdf_path = str(target)
        return target

    logger.info("Téléchargement de %s ...", paper.safe_id)
    try:
        response = requests.get(
            paper.pdf_url,
            timeout=DOWNLOAD_TIMEOUT,
            stream=True,
            headers=HEADERS,
            allow_redirects=True,
        )
        response.raise_for_status()
        with open(target, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        paper.local_pdf_path = str(target)
        return target
    except Exception as e:
        # Ne jamais laisser un fichier partiel sur disque.
        if target.exists():
            target.unlink(missing_ok=True)
        logger.error("Échec du téléchargement de %s : %s", paper.arxiv_id, e)
        raise


def download_papers(
    papers: list[Paper],
    output_dir: Path,
    force: bool = False,
) -> list[Paper]:
    # Télécharge un lot d'articles et renvoie ceux qui ont réussi.
    succeeded: list[Paper] = []
    for paper in tqdm(papers, desc="Téléchargement des PDF", unit="article"):
        try:
            download_pdf(paper, output_dir, force=force)
            succeeded.append(paper)
        except Exception:
            logger.warning("%s ignoré à cause d'une erreur de téléchargement", paper.arxiv_id)
            continue
    return succeeded
