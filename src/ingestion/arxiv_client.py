# Client de recherche arXiv : construit les requêtes et récupère les métadonnées.
import logging

import arxiv

from src.config import ARXIV_DOMAINS
from src.ingestion.models import Paper

logger = logging.getLogger(__name__)


def build_query(domain: str) -> str:
    # Construit une requête arXiv pour un domaine donné.
    #
    #     Les domaines avec mots-clés ajoutent une clause pour préciser une catégorie
    #     trop large, par exemple cs.LG.
    #
    if domain not in ARXIV_DOMAINS:
        raise ValueError(
            f"Domaine inconnu '{domain}'. "
            f"Disponibles : {list(ARXIV_DOMAINS.keys())}"
        )

    spec = ARXIV_DOMAINS[domain]
    category = spec["category"]
    keywords = spec.get("keywords")

    query = f"cat:{category}"
    if keywords:
        kw_clauses = " OR ".join(
            f'(ti:"{kw}" OR abs:"{kw}")' for kw in keywords
        )
        query = f"{query} AND ({kw_clauses})"
    return query


def fetch_papers(domain: str, num_papers: int) -> list[Paper]:
    # Récupère les `num_papers` derniers articles d'un domaine.
    #
    #     Ici on récupère seulement les métadonnées ; les PDF sont téléchargés ensuite.
    #
    query = build_query(domain)
    logger.info("Requête arXiv : %s | num_papers=%d", query, num_papers)

    search = arxiv.Search(
        query=query,
        max_results=num_papers,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )

    # delay_seconds=3 suit la limite de débit recommandée par arXiv pour les clients.
    client = arxiv.Client(
        page_size=min(num_papers, 100),
        delay_seconds=3,
        num_retries=3,
    )

    papers: list[Paper] = []
    for result in client.results(search):
        try:
            paper = Paper(
                arxiv_id=result.get_short_id(),
                title=result.title.strip(),
                authors=[str(a) for a in result.authors],
                abstract=result.summary.strip(),
                published=result.published,
                updated=result.updated,
                pdf_url=result.pdf_url,
                abs_url=result.entry_id,
                primary_category=result.primary_category,
                categories=list(result.categories),
                ingested_domain=domain,
            )
            papers.append(paper)
        except Exception as e:
            logger.warning("Résultat mal formé ignoré : %s", e)

    logger.info("%d articles récupérés depuis arXiv", len(papers))
    return papers
