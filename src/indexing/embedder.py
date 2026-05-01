# Adaptateur sentence-transformer avec sélection automatique du périphérique.
#
# BGE recommande un préfixe pour les requêtes, non utilisé à l'indexation ; c'est
# pour cela que `embed_documents` et `embed_query` restent séparés.
from __future__ import annotations

import logging
from typing import Optional

from src.config import settings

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


# Recommandé par les auteurs de BGE pour les requêtes de recherche.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    # Adaptateur autour d'un modèle SentenceTransformer.
    #
    #     Le modèle est gardé en singleton (~130 Mo pour bge-small) afin de ne payer
    #     le coût de chargement qu'une fois par processus.
    #

    _singleton: Optional["Embedder"] = None

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        # Import tardif pour éviter le coût torch dans les tests qui n'en ont pas besoin.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or settings.embedding_model
        self.device = device or _detect_device()
        self.is_bge = "bge" in self.model_name.lower()

        logger.info("Chargement du modèle d'embedding %r sur %s ...", self.model_name, self.device)
        self.model = SentenceTransformer(self.model_name, device=self.device)
        if hasattr(self.model, "get_embedding_dimension"):
            self.dim = self.model.get_embedding_dimension()
        else:
            self.dim = self.model.get_sentence_embedding_dimension()
        logger.info("Embedder prêt (dim=%d)", self.dim)

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 64,
            convert_to_numpy=True,
            # Les vecteurs normalisés L2 fonctionnent bien avec la distance cosinus.
            normalize_embeddings=True,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        if self.is_bge:
            text = BGE_QUERY_PREFIX + text
        vec = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vec.tolist()

    @classmethod
    def get(cls) -> "Embedder":
        if cls._singleton is None:
            cls._singleton = cls()
        return cls._singleton

    @classmethod
    def reset(cls) -> None:
        cls._singleton = None
