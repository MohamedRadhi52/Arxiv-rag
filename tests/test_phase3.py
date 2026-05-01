# Tests unitaires de l'embedder et de ChromaStore.
#
# Un FakeEmbedder est injecté pour éviter tout téléchargement des poids BGE
# depuis HuggingFace. Un test fumée sur le vrai modèle existe, mais reste ignoré
# par défaut.
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.indexing.chunker import chunk_paper
from src.indexing.embedder import BGE_QUERY_PREFIX, Embedder
from src.indexing.vector_store import ChromaStore
from src.ingestion.models import Paper


class FakeEmbedder:
    # Embedder déterministe basé sur un hash, utilisé dans les tests.

    def __init__(self, dim: int = 16):
        self.dim = dim
        self.is_bge = True
        self.last_query_text = None

    def _vec(self, text: str) -> list[float]:
        import hashlib
        h = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [b / 255.0 for b in h[: self.dim]]
        norm = sum(x * x for x in raw) ** 0.5 or 1.0
        return [x / norm for x in raw]

    def embed_documents(self, texts, batch_size=32):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        if self.is_bge:
            text = BGE_QUERY_PREFIX + text
        self.last_query_text = text
        return self._vec(text)


def make_paper(arxiv_id="2401.12345v1", domain="Computer Vision") -> Paper:
    now = datetime.now(timezone.utc)
    return Paper(
        arxiv_id=arxiv_id,
        title="A Toy Test Paper",
        authors=["Alice", "Bob"],
        abstract="Test abstract.",
        published=now, updated=now,
        pdf_url=f"http://arxiv.org/pdf/{arxiv_id}",
        abs_url=f"http://arxiv.org/abs/{arxiv_id}",
        primary_category="cs.CV",
        categories=["cs.CV"],
        ingested_domain=domain,
    )


def make_sample_chunks(paper: Paper):
    sections = [
        ("Abstract", "We propose a transformer for vision tasks. " * 20),
        ("Method", "Our approach uses self-attention layers. " * 20),
        ("Results", "We achieve state of the art on ImageNet. " * 20),
    ]
    return chunk_paper(paper, sections, chunk_size=300, chunk_overlap=50)


def test_bge_query_prefix_constant():
    assert "Represent this sentence for searching" in BGE_QUERY_PREFIX


def test_fake_embedder_deterministic():
    e = FakeEmbedder()
    v1 = e.embed_documents(["hello"])[0]
    v2 = e.embed_documents(["hello"])[0]
    assert v1 == v2
    assert e.embed_documents(["hello"])[0] != e.embed_documents(["world"])[0]


def test_fake_embedder_query_uses_prefix():
    e = FakeEmbedder()
    e.embed_query("what is attention?")
    assert e.last_query_text.startswith(BGE_QUERY_PREFIX)


def test_chroma_store_starts_empty(tmp_path: Path):
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    assert store.count() == 0


def test_chroma_store_add_and_count(tmp_path: Path):
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    chunks = make_sample_chunks(make_paper())
    n = store.add_chunks(chunks)
    assert n == len(chunks)
    assert store.count() == len(chunks)


def test_chroma_store_upsert_idempotent(tmp_path: Path):
    # Réindexer les mêmes passages ne doit pas créer de doublons.
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    chunks = make_sample_chunks(make_paper())

    store.add_chunks(chunks)
    count1 = store.count()

    store.add_chunks(chunks)
    count2 = store.count()

    assert count1 == count2


def test_chroma_store_has_paper(tmp_path: Path):
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    paper = make_paper("2401.11111v1")
    store.add_chunks(make_sample_chunks(paper))

    assert store.has_paper("2401.11111v1") is True
    assert store.has_paper("nonexistent") is False


def test_chroma_store_list_indexed_arxiv_ids(tmp_path: Path):
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    store.add_chunks(make_sample_chunks(make_paper("2401.00001v1")))
    store.add_chunks(make_sample_chunks(make_paper("2401.00002v1")))

    indexed = store.list_indexed_arxiv_ids()
    assert indexed == {"2401.00001v1", "2401.00002v1"}


def test_chroma_store_search_returns_results(tmp_path: Path):
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    chunks = make_sample_chunks(make_paper())
    store.add_chunks(chunks)

    results = store.search("vision transformer", top_k=3)
    assert len(results) == 3
    for r in results:
        assert "chunk_id" in r and "text" in r and "metadata" in r
        assert "distance" in r and "score" in r
        assert 0.0 <= r["score"] <= 1.0


def test_chroma_store_search_with_domain_filter(tmp_path: Path):
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    store.add_chunks(make_sample_chunks(make_paper("2401.00001v1", domain="Computer Vision")))
    store.add_chunks(make_sample_chunks(make_paper("2401.00002v1", domain="Reinforcement Learning")))

    results = store.search("query", top_k=10, domain="Computer Vision")
    assert all(r["metadata"]["paper_ingested_domain"] == "Computer Vision" for r in results)
    assert all(r["metadata"]["arxiv_id"] == "2401.00001v1" for r in results)


def test_chroma_store_search_with_section_filter(tmp_path: Path):
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    store.add_chunks(make_sample_chunks(make_paper()))

    results = store.search("query", top_k=10, section="Method")
    assert len(results) > 0
    assert all(r["metadata"]["section"] == "Method" for r in results)


def test_chroma_store_search_with_combined_filters(tmp_path: Path):
    # Combiner les filtres domaine et section demande une clause $and côté Chroma.
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    store.add_chunks(make_sample_chunks(make_paper("2401.00001v1", domain="Computer Vision")))
    store.add_chunks(make_sample_chunks(make_paper("2401.00002v1", domain="Reinforcement Learning")))

    results = store.search("query", top_k=10, domain="Computer Vision", section="Abstract")
    assert all(r["metadata"]["paper_ingested_domain"] == "Computer Vision" for r in results)
    assert all(r["metadata"]["section"] == "Abstract" for r in results)


def test_chroma_store_delete_paper(tmp_path: Path):
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    store.add_chunks(make_sample_chunks(make_paper("2401.00001v1")))
    store.add_chunks(make_sample_chunks(make_paper("2401.00002v1")))
    total_before = store.count()

    store.delete_paper("2401.00001v1")

    assert not store.has_paper("2401.00001v1")
    assert store.has_paper("2401.00002v1")
    assert store.count() < total_before


def test_chroma_store_persistence(tmp_path: Path):
    # Réouvrir le store doit retrouver les données déjà persistées.
    persist_dir = tmp_path / "chroma"

    s1 = ChromaStore(persist_dir=persist_dir, embedder=FakeEmbedder())
    s1.add_chunks(make_sample_chunks(make_paper()))
    count = s1.count()
    assert count > 0
    del s1

    s2 = ChromaStore(persist_dir=persist_dir, embedder=FakeEmbedder())
    assert s2.count() == count


def test_chroma_metadata_includes_ingested_domain(tmp_path: Path):
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    store.add_chunks(make_sample_chunks(make_paper(domain="Robotics")))

    results = store.search("anything", top_k=1)
    assert results[0]["metadata"]["paper_ingested_domain"] == "Robotics"


@pytest.mark.skipif(
    os.environ.get("SKIP_HF_DOWNLOAD") == "1",
    reason="Téléchargement HuggingFace ignoré (retirez SKIP_HF_DOWNLOAD pour lancer ce test)",
)
def test_real_embedder_smoke():
    # Test fumée sur le vrai modèle BGE, ignoré par défaut en CI.
    Embedder.reset()
    emb = Embedder.get()
    vec = emb.embed_documents(["hello world"])
    assert len(vec) == 1
    assert len(vec[0]) == emb.dim
    assert emb.dim > 0

    qvec = emb.embed_query("what is attention?")
    assert len(qvec) == emb.dim


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
