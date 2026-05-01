# Analyse PDF avec pdfplumber et cache disque du texte extrait.
#
# pdfplumber gère mieux les mises en page en deux colonnes que pypdf, au prix
# d'une extraction plus lente. Le cache évite de relire les PDF à chaque indexation.
import logging
import re
from pathlib import Path

import pdfplumber

from src.config import PROJECT_ROOT
from src.ingestion.models import Paper

logger = logging.getLogger(__name__)

PARSED_TEXT_DIR = PROJECT_ROOT / "data" / "parsed_text"

# Ligatures Unicode fréquentes dans les PDF générés avec LaTeX.
LIGATURES = {
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb00": "ff",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb06": "st",
}


def clean_text(text: str) -> str:
    # Nettoie le texte extrait d'un PDF.
    #
    #     - Remplace les ligatures Unicode fréquentes.
    #     - Recolle les mots coupés par une césure de fin de ligne.
    #     - Réduit les espaces tout en gardant les séparations de paragraphes.
    #
    for lig, rep in LIGATURES.items():
        text = text.replace(lig, rep)

    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_pdf(pdf_path: Path) -> str:
    # Extrait tout le texte d'un PDF, page par page.
    pdf_path = Path(pdf_path)
    pages_text: list[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            try:
                # x_tolerance/y_tolerance aident sur les mises en page en colonnes.
                txt = page.extract_text(x_tolerance=2, y_tolerance=2) or ""
                pages_text.append(txt)
            except Exception as e:
                logger.warning("Échec sur la page %d de %s : %s", i + 1, pdf_path.name, e)
                pages_text.append("")

    return clean_text("\n\n".join(pages_text))


def parse_paper(paper: Paper, use_cache: bool = True) -> str:
    # Analyse le PDF local d'un article et renvoie son texte nettoyé.
    #
    #     Le résultat est mis en cache dans `data/parsed_text/`.
    #
    if not paper.local_pdf_path:
        raise ValueError(f"L'article {paper.arxiv_id} n'a pas de PDF local. Lancez l'ingestion d'abord.")

    pdf_path = Path(paper.local_pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF introuvable : {pdf_path}")

    PARSED_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = PARSED_TEXT_DIR / f"{paper.safe_id}.txt"

    if use_cache and cache_path.exists():
        logger.debug("Cache trouvé pour %s", paper.safe_id)
        return cache_path.read_text(encoding="utf-8")

    logger.info("Analyse du PDF %s ...", paper.safe_id)
    text = extract_text_from_pdf(pdf_path)
    cache_path.write_text(text, encoding="utf-8")
    logger.info("Texte extrait mis en cache (%d caractères) dans %s", len(text), cache_path.name)
    return text
