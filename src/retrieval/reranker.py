# Reranker CrossEncoder.
#
# Un CrossEncoder reçoit les paires (requête, passage) ensemble et produit un
# score d'affinité plus précis qu'une similarité cosinus de bi-encodeur, mais
# plus coûteux. Il est appliqué ici aux meilleurs candidats du retriever rapide.
#
# Modèle par défaut : cross-encoder/ms-marco-MiniLM-L-6-v2 (~80 Mo).
from __future__ import annotations

import logging
import math
from typing import Optional

from src.config import settings
from src.retrieval.models import RetrievalResult

logger = logging.getLogger(__name__)


def _detect_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _sigmoid(x: float) -> float:
    # Sigmoïde scalaire stable, bornée pour éviter les overflows.
    if x >= 500:
        return 1.0
    if x <= -500:
        return 0.0
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class Reranker:
    # Encapsule un CrossEncoder de sentence-transformers.
    #
    #     Les CrossEncoders entraînés sur MS-MARCO renvoient des logits non bornés.
    #     On les passe dans une sigmoïde pour obtenir un score dans [0, 1].
    #

    _singleton: Optional["Reranker"] = None

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name or settings.reranker_model
        self.device = device or _detect_device()

        logger.info("Chargement du reranker %r sur %s ...", self.model_name, self.device)
        self.model = CrossEncoder(self.model_name, device=self.device)
        logger.info("Reranker prêt")

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: Optional[int] = None,
        batch_size: int = 32,
    ) -> list[RetrievalResult]:
        # Réordonne une liste de résultats de recherche.
        #
        #         Renvoie une nouvelle liste triée par rerank_score décroissant. Les
        #         entrées d'origine ne sont pas modifiées.
        #
        if not results:
            return []

        pairs = [[query, r.text] for r in results]
        raw_scores = self.model.predict(
            pairs,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        normalized = [_sigmoid(float(s)) for s in raw_scores]

        scored = []
        for r, s in zip(results, normalized):
            new_r = r.model_copy(update={
                "rerank_score": s,
                "score": s,
                "sources": list(r.sources) + ["rerank"],
            })
            scored.append(new_r)

        scored.sort(key=lambda r: r.rerank_score, reverse=True)

        for rank, r in enumerate(scored, start=1):
            r.rerank_rank = rank

        if top_k is not None:
            scored = scored[:top_k]

        logger.info(
            "Reranking %d -> %d (meilleur score=%.3f)",
            len(results), len(scored),
            scored[0].rerank_score if scored else 0.0,
        )
        return scored

    @classmethod
    def get(cls) -> "Reranker":
        if cls._singleton is None:
            cls._singleton = cls()
        return cls._singleton

    @classmethod
    def reset(cls) -> None:
        cls._singleton = None
