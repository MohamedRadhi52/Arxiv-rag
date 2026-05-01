# Stockage JSON des métadonnées des articles, indexé par arxiv_id.
import json
import logging
from pathlib import Path
from typing import Optional

from src.ingestion.models import Paper

logger = logging.getLogger(__name__)


class MetadataStore:
    # Encapsule un fichier JSON contenant tous les articles ingérés.

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._papers: dict[str, Paper] = self._load()

    def _load(self) -> dict[str, Paper]:
        if not self.path.exists():
            return {}
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            return {pid: Paper(**pdata) for pid, pdata in raw.items()}
        except Exception as e:
            logger.error(
                "Impossible de charger %s : %s. Démarrage avec un stock vide.",
                self.path, e,
            )
            return {}

    def save(self) -> None:
        # mode='json' sérialise les datetime en chaînes ISO.
        data = {
            pid: paper.model_dump(mode="json")
            for pid, paper in self._papers.items()
        }
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info("%d articles sauvegardés dans %s", len(self._papers), self.path)

    def add(self, paper: Paper) -> None:
        self._papers[paper.arxiv_id] = paper

    def add_many(self, papers: list[Paper]) -> None:
        for p in papers:
            self.add(p)

    def get(self, arxiv_id: str) -> Optional[Paper]:
        return self._papers.get(arxiv_id)

    def exists(self, arxiv_id: str) -> bool:
        return arxiv_id in self._papers

    def list_all(self) -> list[Paper]:
        return list(self._papers.values())

    def list_by_domain(self, domain: str) -> list[Paper]:
        return [p for p in self._papers.values() if p.ingested_domain == domain]

    def __len__(self) -> int:
        return len(self._papers)

    def __contains__(self, arxiv_id: str) -> bool:
        return self.exists(arxiv_id)
