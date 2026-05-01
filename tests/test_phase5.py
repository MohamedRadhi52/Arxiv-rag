# Tests unitaires du reranker et du pipeline de recherche.
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.indexing.chunker import chunk_paper
from src.indexing.vector_store import ChromaStore
from src.retrieval.bm25_index import BM25Index
from src.retrieval.models import RetrievalResult
from src.retrieval.pipeline import CONFIGS, RetrievalPipeline, compare_configs
from src.retrieval.reranker import Reranker, _sigmoid
from src.ingestion.models import Paper


class FakeEmbedder:
    def __init__(self, dim: int = 16):
        self.dim = dim
        self.is_bge = True

    def _vec(self, t):
        import hashlib
        h = hashlib.sha256(t.encode("utf-8")).digest()
        raw = [b / 255.0 for b in h[: self.dim]]
        n = sum(x * x for x in raw) ** 0.5 or 1.0
        return [x / n for x in raw]

    def embed_documents(self, texts, batch_size=32):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeReranker:
    # Substitut simple du vrai CrossEncoder.
    #
    #     Score = nombre de tokens de requête présents dans le document, normalisé
    #     par la longueur de la requête. C'est suffisant pour vérifier le câblage.
    #

    def __init__(self):
        self.calls = 0

    def rerank(self, query, results, top_k=None, batch_size=32):
        self.calls += 1
        if not results:
            return []

        query_tokens = set(query.lower().split())
        scored = []
        for r in results:
            doc_tokens = set(r.text.lower().split())
            overlap = len(query_tokens & doc_tokens)
            score = overlap / max(len(query_tokens), 1)
            new_r = r.model_copy(update={
                "rerank_score": score,
                "score": score,
                "sources": list(r.sources) + ["rerank"],
            })
            scored.append(new_r)

        scored.sort(key=lambda r: r.rerank_score, reverse=True)
        for rank, r in enumerate(scored, start=1):
            r.rerank_rank = rank

        return scored[:top_k] if top_k else scored


def make_paper(arxiv_id="2401.12345v1", domain="Computer Vision") -> Paper:
    now = datetime.now(timezone.utc)
    return Paper(
        arxiv_id=arxiv_id, title="Toy Paper",
        authors=["Alice"], abstract="Test.",
        published=now, updated=now,
        pdf_url=f"http://x/{arxiv_id}", abs_url=f"http://x/{arxiv_id}",
        primary_category="cs.CV", categories=["cs.CV"],
        ingested_domain=domain,
    )


def _setup_chroma(tmp_path):
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    sections_p1 = [
        ("Abstract", "Vision transformer for image classification on ImageNet. " * 6),
        ("Method", "Self-attention mechanism over image patches with positional encoding. " * 6),
        ("Results", "We achieve state of the art accuracy. " * 6),
    ]
    sections_p2 = [
        ("Abstract", "Reinforcement learning policy gradients for robotic control. " * 6),
        ("Method", "Proximal policy optimization with clipped objective. " * 6),
    ]
    chunks = chunk_paper(make_paper("p1", "Computer Vision"), sections_p1, 300, 50)
    chunks += chunk_paper(make_paper("p2", "Reinforcement Learning"), sections_p2, 300, 50)
    store.add_chunks(chunks)
    return store


def test_sigmoid_zero():
    assert abs(_sigmoid(0.0) - 0.5) < 1e-9


def test_sigmoid_monotonic():
    assert _sigmoid(-2) < _sigmoid(0) < _sigmoid(2)


def test_sigmoid_bounded():
    # Ne doit pas overflow sur des valeurs extrêmes.
    assert 0.0 <= _sigmoid(-1000) < 0.001
    assert 0.999 < _sigmoid(1000) <= 1.0
    assert 0.0 <= _sigmoid(-500) < 0.01
    assert 0.99 < _sigmoid(500) <= 1.0


def test_fake_reranker_sanity(tmp_path: Path):
    chroma = _setup_chroma(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    pipeline = RetrievalPipeline(
        config="hybrid_rerank", chroma=chroma, bm25=bm25,
        reranker=FakeReranker(),
    )
    results = pipeline.retrieve("vision transformer attention", top_k=3)
    assert len(results) > 0
    assert all(r.rerank_score is not None for r in results)


def test_pipeline_invalid_config_raises(tmp_path: Path):
    chroma = _setup_chroma(tmp_path)
    with pytest.raises(ValueError, match="Configuration inconnue"):
        RetrievalPipeline(config="magic", chroma=chroma)


def test_pipeline_semantic_config(tmp_path: Path):
    chroma = _setup_chroma(tmp_path)
    pipeline = RetrievalPipeline(config="semantic", chroma=chroma)
    results = pipeline.retrieve("transformer", top_k=3)
    assert 0 < len(results) <= 3
    for r in results:
        assert r.semantic_score is not None
        assert r.rerank_score is None
        assert "semantic" in r.sources
        assert "rerank" not in r.sources


def test_pipeline_hybrid_config(tmp_path: Path):
    chroma = _setup_chroma(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    pipeline = RetrievalPipeline(config="hybrid", chroma=chroma, bm25=bm25)
    results = pipeline.retrieve("transformer attention", top_k=3)
    assert 0 < len(results) <= 3
    for r in results:
        assert r.rerank_score is None
        assert "rerank" not in r.sources


def test_pipeline_hybrid_rerank_config(tmp_path: Path):
    chroma = _setup_chroma(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    pipeline = RetrievalPipeline(
        config="hybrid_rerank", chroma=chroma, bm25=bm25,
        reranker=FakeReranker(),
    )
    results = pipeline.retrieve("vision transformer attention image", top_k=3)
    assert len(results) > 0
    for r in results:
        assert r.rerank_score is not None
        assert r.rerank_rank is not None
        assert "rerank" in r.sources
    scores = [r.rerank_score for r in results]
    assert scores == sorted(scores, reverse=True)
    ranks = [r.rerank_rank for r in results]
    assert ranks == list(range(1, len(results) + 1))


def test_pipeline_n_retrieve_larger_with_rerank(tmp_path: Path):
    # Le reranking profite d'un pool initial de candidats plus large.
    chroma = _setup_chroma(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)

    p_no_rerank = RetrievalPipeline(config="hybrid", chroma=chroma, bm25=bm25)
    p_rerank = RetrievalPipeline(
        config="hybrid_rerank", chroma=chroma, bm25=bm25,
        reranker=FakeReranker(),
    )
    assert p_rerank.n_retrieve >= p_no_rerank.n_retrieve


def test_pipeline_score_updated_after_rerank(tmp_path: Path):
    # Après reranking, le score final doit être le score de rerank.
    chroma = _setup_chroma(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    pipeline = RetrievalPipeline(
        config="hybrid_rerank", chroma=chroma, bm25=bm25,
        reranker=FakeReranker(),
    )
    results = pipeline.retrieve("vision transformer attention image", top_k=3)
    for r in results:
        assert r.score == r.rerank_score


def test_pipeline_respects_domain_filter(tmp_path: Path):
    chroma = _setup_chroma(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    pipeline = RetrievalPipeline(
        config="hybrid_rerank", chroma=chroma, bm25=bm25,
        reranker=FakeReranker(),
    )
    results = pipeline.retrieve(
        "transformer", top_k=10, domain="Computer Vision",
    )
    assert len(results) > 0
    assert all(
        r.metadata["paper_ingested_domain"] == "Computer Vision"
        for r in results
    )


def test_pipeline_empty_query_returns_empty_after_rerank(tmp_path: Path):
    chroma = _setup_chroma(tmp_path)
    pipeline = RetrievalPipeline(
        config="hybrid_rerank", chroma=chroma,
        reranker=FakeReranker(),
    )
    results = pipeline.retrieve(
        "anything", top_k=3,
        domain="Computer Vision",
        section="NonExistentSection",
    )
    assert results == []


def test_compare_configs_returns_dict(tmp_path: Path):
    chroma = _setup_chroma(tmp_path)

    out = compare_configs(
        "vision transformer",
        configs=["semantic", "hybrid", "hybrid_rerank"],
        top_k=2,
        chroma=chroma,
        reranker=FakeReranker(),
    )
    assert set(out.keys()) == {"semantic", "hybrid", "hybrid_rerank"}
    for cfg, results in out.items():
        assert len(results) <= 2
        assert all(isinstance(r, RetrievalResult) for r in results)

    assert all(r.rerank_score is not None for r in out["hybrid_rerank"])
    assert all(r.rerank_score is None for r in out["semantic"])
    assert all(r.rerank_score is None for r in out["hybrid"])


@pytest.mark.skipif(
    os.environ.get("SKIP_HF_DOWNLOAD") == "1",
    reason="Téléchargement HuggingFace ignoré",
)
def test_real_reranker_smoke():
    # Test fumée sur le vrai CrossEncoder, ignoré par défaut.
    Reranker.reset()
    reranker = Reranker.get()

    cand1 = RetrievalResult(
        chunk_id="c1", text="Transformers use self-attention for sequence modeling.",
        metadata={"paper_title": "T1"}, score=0.5,
    )
    cand2 = RetrievalResult(
        chunk_id="c2", text="The cat sat on the mat.",
        metadata={"paper_title": "T2"}, score=0.5,
    )
    out = reranker.rerank("attention mechanism", [cand1, cand2])
    assert out[0].chunk_id == "c1"
    assert 0.0 <= out[0].rerank_score <= 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
