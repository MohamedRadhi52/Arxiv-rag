# Stockage ChromaDB persistant avec upserts idempotents.
#
# Une seule collection `arxiv_papers` est utilisée. Le filtrage par domaine ou
# section se fait au moment de la requête via la clause `where` de Chroma.
#
# Les embeddings sont calculés par notre Embedder pour contrôler le batching, le
# préfixe de requête BGE et l'injection d'un faux embedder dans les tests.
from __future__ import annotations

import logging
from typing import Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.config import settings as app_settings
from src.indexing.embedder import Embedder
from src.indexing.models import Chunk

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION_NAME = "arxiv_papers"


class ChromaStore:
    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedder: Optional[Embedder] = None,
    ):
        self.persist_dir = str(persist_dir or app_settings.chroma_dir)
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        # L'espace cosinus correspond aux embeddings BGE normalisés.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = embedder
        logger.info(
            "ChromaStore: %s (collection='%s', %d items)",
            self.persist_dir, collection_name, self.collection.count(),
        )

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder.get()
        return self._embedder

    def add_chunks(self, chunks: list[Chunk], batch_size: int = 64) -> int:
        # Upsert une liste de passages et renvoie le nombre indexé.
        if not chunks:
            return 0

        n_total = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            ids = [c.chunk_id for c in batch]
            texts = [c.text for c in batch]
            metadatas = [c.to_chroma_metadata() for c in batch]
            embeddings = self.embedder.embed_documents(texts, batch_size=batch_size)

            # upsert est idempotent : réindexer le même chunk_id le remplace.
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
            n_total += len(batch)
            logger.debug("Batch upserté %d-%d", start, start + len(batch))

        logger.info("%d passages indexés (taille collection : %d)", n_total, self.collection.count())
        return n_total

    def count(self) -> int:
        return self.collection.count()

    def has_paper(self, arxiv_id: str) -> bool:
        result = self.collection.get(
            where={"arxiv_id": arxiv_id},
            limit=1,
            include=[],
        )
        return bool(result.get("ids"))

    def list_indexed_arxiv_ids(self) -> set[str]:
        result = self.collection.get(include=["metadatas"])
        return {m["arxiv_id"] for m in (result.get("metadatas") or []) if "arxiv_id" in m}

    def search(
        self,
        query: str,
        top_k: int = 10,
        domain: Optional[str] = None,
        section: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        # Recherche sémantique avec filtres de métadonnées optionnels.
        #
        #         Renvoie des dictionnaires avec chunk_id, text, metadata, distance et score
        #         (score = 1 - distance cosinus).
        #
        where_clauses = []
        if domain:
            where_clauses.append({"paper_ingested_domain": domain})
        if section:
            where_clauses.append({"section": section})

        # Chroma demande `$and` quand plusieurs clauses sont combinées.
        where: Optional[dict] = None
        if len(where_clauses) == 1:
            where = where_clauses[0]
        elif len(where_clauses) > 1:
            where = {"$and": where_clauses}

        qvec = self.embedder.embed_query(query)
        result = self.collection.query(
            query_embeddings=[qvec],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = result["ids"][0]
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result["distances"][0]

        return [
            {
                "chunk_id": cid,
                "text": doc,
                "metadata": meta,
                "distance": dist,
                "score": 1.0 - dist,
            }
            for cid, doc, meta, dist in zip(ids, docs, metas, dists)
        ]

    def delete_paper(self, arxiv_id: str) -> int:
        before = self.collection.count()
        self.collection.delete(where={"arxiv_id": arxiv_id})
        deleted = before - self.collection.count()
        logger.info("%d passages supprimés pour arxiv_id=%s", deleted, arxiv_id)
        return deleted

    def reset(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
