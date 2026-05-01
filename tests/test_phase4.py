# Tests unitaires de RRF, BM25 et du retriever hybride.
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.indexing.chunker import chunk_paper
from src.indexing.vector_store import ChromaStore
from src.retrieval.bm25_index import BM25Index, tokenize
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.models import RetrievalResult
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


def make_paper(arxiv_id="2401.12345v1", domain="Computer Vision") -> Paper:
    now = datetime.now(timezone.utc)
    return Paper(
        arxiv_id=arxiv_id, title="A Toy Test Paper",
        authors=["Alice", "Bob"], abstract="Test abstract.",
        published=now, updated=now,
        pdf_url=f"http://arxiv.org/pdf/{arxiv_id}",
        abs_url=f"http://arxiv.org/abs/{arxiv_id}",
        primary_category="cs.CV", categories=["cs.CV"],
        ingested_domain=domain,
    )


def test_rrf_empty_input():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[]]) == []


def test_rrf_single_ranker():
    out = reciprocal_rank_fusion([["a", "b", "c"]], k=60)
    ids = [x[0] for x in out]
    assert ids == ["a", "b", "c"]
    assert out[0][1] > out[1][1] > out[2][1]


def test_rrf_known_values():
    out = reciprocal_rank_fusion([["x"]], k=60)
    assert abs(out[0][1] - 1.0 / 61) < 1e-9


def test_rrf_combines_two_rankers():
    rankings = [["a", "b"], ["a", "c"]]
    out = dict(reciprocal_rank_fusion(rankings, k=60))
    assert abs(out["a"] - 2.0 / 61) < 1e-9
    assert abs(out["b"] - 1.0 / 62) < 1e-9
    assert out["a"] > out["b"] and out["a"] > out["c"]


def test_rrf_includes_all_docs_from_any_ranker():
    out = dict(reciprocal_rank_fusion([["a", "b"], ["c", "d"]]))
    assert set(out.keys()) == {"a", "b", "c", "d"}


def test_rrf_deterministic_tiebreak():
    out = reciprocal_rank_fusion([["b"], ["a"]], k=60)
    assert [x[0] for x in out] == ["a", "b"]


def test_rrf_k_parameter_dampens_top_rank_advantage():
    small_k = dict(reciprocal_rank_fusion([["a", "b"]], k=1))
    large_k = dict(reciprocal_rank_fusion([["a", "b"]], k=1000))
    assert small_k["a"] / small_k["b"] > large_k["a"] / large_k["b"]


def test_tokenize_lowercases():
    assert "transformer" in tokenize("Transformer Architecture")


def test_tokenize_filters_stopwords():
    tokens = tokenize("the cat is on the mat")
    assert "cat" in tokens and "mat" in tokens
    assert "the" not in tokens and "is" not in tokens


def test_tokenize_keeps_hyphenated():
    tokens = tokenize("self-attention layer")
    assert "self-attention" in tokens or "self" in tokens


def test_tokenize_handles_punctuation():
    tokens = tokenize("Hello, world! How are you?")
    assert "hello" in tokens and "world" in tokens


def _make_bm25_corpus():
    # Corpus assez grand pour donner un IDF pertinent à BM25Okapi.
    #
    #     BM25Okapi donne un IDF non positif aux tokens présents dans plus de la
    #     moitié du corpus ; le terme cible ('transformer') reste donc rare ici.
    #
    return BM25Index(
        chunk_ids=[f"c{i}" for i in range(1, 11)],
        documents=[
            "transformer architecture for image classification",
            "reinforcement learning with policy gradients",
            "vision transformer attention mechanism",
            "deep neural network training procedures",
            "convolutional networks for object detection",
            "graph neural networks for molecules",
            "diffusion models for image generation",
            "recurrent networks for sequence modeling",
            "language model pretraining and fine-tuning",
            "self-supervised learning approaches",
        ],
        metadatas=[
            {"section": "Abstract", "paper_ingested_domain": "Computer Vision",
             "arxiv_id": f"p{i}", "paper_title": f"T{i}"}
            if i in (1, 3, 4, 5, 7) else
            {"section": "Method", "paper_ingested_domain": "Reinforcement Learning",
             "arxiv_id": f"p{i}", "paper_title": f"T{i}"}
            for i in range(1, 11)
        ],
    )


def test_bm25_search_returns_relevant_results():
    bm25 = _make_bm25_corpus()
    results = bm25.search("transformer", top_k=4)
    ids = [r.chunk_id for r in results]
    assert "c1" in ids[:2] and "c3" in ids[:2]


def test_bm25_search_attaches_scores_and_ranks():
    bm25 = _make_bm25_corpus()
    results = bm25.search("transformer", top_k=4)
    assert all(r.bm25_score is not None for r in results)
    assert all(r.bm25_rank is not None for r in results)
    assert all(r.semantic_score is None for r in results)
    assert all("bm25" in r.sources for r in results)
    assert [r.bm25_rank for r in results] == list(range(1, len(results) + 1))


def test_bm25_search_filter_by_domain():
    bm25 = _make_bm25_corpus()
    results = bm25.search("learning", top_k=10, domain="Reinforcement Learning")
    assert len(results) > 0
    assert all(r.metadata["paper_ingested_domain"] == "Reinforcement Learning" for r in results)


def test_bm25_search_filter_by_section():
    bm25 = _make_bm25_corpus()
    results = bm25.search("learning networks", top_k=10, section="Method")
    assert len(results) > 0
    assert all(r.metadata["section"] == "Method" for r in results)


def test_bm25_empty_query_returns_empty():
    bm25 = _make_bm25_corpus()
    # 'the' est filtré comme stopword, il ne reste donc aucun token.
    assert bm25.search("the", top_k=5) == []


def test_bm25_from_empty_chunks_raises():
    with pytest.raises(ValueError):
        BM25Index(chunk_ids=[], documents=[], metadatas=[])


def _setup_chroma_with_papers(tmp_path):
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())

    sections_p1 = [
        ("Abstract", "We propose a transformer for vision tasks. " * 8),
        ("Method", "Our self-attention mechanism scales linearly. " * 8),
    ]
    sections_p2 = [
        ("Abstract", "Reinforcement learning with policy gradients. " * 8),
        ("Method", "We use proximal policy optimization. " * 8),
    ]
    chunks = chunk_paper(make_paper("p1", "Computer Vision"), sections_p1, 300, 50)
    chunks += chunk_paper(make_paper("p2", "Reinforcement Learning"), sections_p2, 300, 50)
    store.add_chunks(chunks)
    return store


def test_hybrid_retriever_modes_all_return_results(tmp_path: Path):
    chroma = _setup_chroma_with_papers(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)

    for mode in ["semantic", "bm25", "hybrid"]:
        retriever = HybridRetriever(chroma=chroma, bm25=bm25, mode=mode)
        results = retriever.retrieve("transformer attention", top_k=3)
        assert len(results) > 0, f"Le mode {mode!r} n'a renvoyé aucun résultat"
        assert all(isinstance(r, RetrievalResult) for r in results)


def test_hybrid_retriever_invalid_mode_raises(tmp_path: Path):
    chroma = _setup_chroma_with_papers(tmp_path)
    with pytest.raises(ValueError, match="Mode inconnu"):
        HybridRetriever(chroma=chroma, mode="magic")


def test_hybrid_mode_carries_scores_from_both_sources(tmp_path: Path):
    # Au moins un résultat doit porter les scores des deux sources après fusion.
    chroma = _setup_chroma_with_papers(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    retriever = HybridRetriever(chroma=chroma, bm25=bm25, mode="hybrid")

    results = retriever.retrieve("transformer attention vision", top_k=10)
    has_both = any(
        r.semantic_score is not None and r.bm25_score is not None
        for r in results
    )
    assert has_both


def test_hybrid_respects_top_k(tmp_path: Path):
    chroma = _setup_chroma_with_papers(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    retriever = HybridRetriever(chroma=chroma, bm25=bm25, mode="hybrid")

    results = retriever.retrieve("vision", top_k=2)
    assert len(results) <= 2


def test_hybrid_respects_domain_filter(tmp_path: Path):
    chroma = _setup_chroma_with_papers(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    retriever = HybridRetriever(chroma=chroma, bm25=bm25, mode="hybrid")

    results = retriever.retrieve(
        "transformer", top_k=10, domain="Computer Vision",
    )
    assert all(
        r.metadata["paper_ingested_domain"] == "Computer Vision"
        for r in results
    )


def test_hybrid_results_sorted_by_score(tmp_path: Path):
    chroma = _setup_chroma_with_papers(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    retriever = HybridRetriever(chroma=chroma, bm25=bm25, mode="hybrid")

    results = retriever.retrieve("transformer attention", top_k=10)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
