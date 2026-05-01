# Tests unitaires des prompts, du post-traitement et du générateur RAG complet.
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.generation.generator import (
    RAGGenerator,
    deduplicate_chunks_by_paper,
    extract_citation_numbers,
    linkify_citations,
)
from src.generation.models import Citation, RAGAnswer
from src.generation.prompts import (
    NO_ANSWER_MARKER,
    SYSTEM_PROMPT,
    build_user_prompt,
    format_citation_block,
)
from src.indexing.chunker import chunk_paper
from src.indexing.vector_store import ChromaStore
from src.retrieval.bm25_index import BM25Index
from src.retrieval.models import RetrievalResult
from src.retrieval.pipeline import RetrievalPipeline
from src.ingestion.models import Paper


class FakeEmbedder:
    def __init__(self, dim=16):
        self.dim = dim
        self.is_bge = True

    def _vec(self, t):
        import hashlib
        h = hashlib.sha256(t.encode()).digest()
        raw = [b / 255 for b in h[: self.dim]]
        n = sum(x * x for x in raw) ** 0.5 or 1
        return [x / n for x in raw]

    def embed_documents(self, ts, batch_size=32):
        return [self._vec(t) for t in ts]

    def embed_query(self, t):
        return self._vec(t)


class FakeReranker:
    def rerank(self, query, results, top_k=None, batch_size=32):
        if not results:
            return []
        qt = set(query.lower().split())
        scored = []
        for r in results:
            dt = set(r.text.lower().split())
            score = len(qt & dt) / max(len(qt), 1)
            scored.append(r.model_copy(update={
                "rerank_score": score, "score": score,
                "sources": list(r.sources) + ["rerank"],
            }))
        scored.sort(key=lambda r: r.rerank_score, reverse=True)
        for i, r in enumerate(scored, 1):
            r.rerank_rank = i
        return scored[:top_k] if top_k else scored


class FakeLLM:
    # Faux LLM qui renvoie une réponse fixe et enregistre les appels.

    def __init__(self, response: str = "Réponse simulée [1]."):
        self.response = response
        self.calls: list[dict] = []

    def complete(self, system, user, temperature=0.1, max_tokens=1024):
        self.calls.append({
            "system": system, "user": user,
            "temperature": temperature, "max_tokens": max_tokens,
        })
        return self.response


def make_paper(arxiv_id="2401.12345v1", title="Toy Paper", domain="Computer Vision") -> Paper:
    now = datetime.now(timezone.utc)
    return Paper(
        arxiv_id=arxiv_id, title=title,
        authors=["Alice", "Bob"], abstract="Test.",
        published=now, updated=now,
        pdf_url=f"http://arxiv.org/pdf/{arxiv_id}",
        abs_url=f"http://arxiv.org/abs/{arxiv_id}",
        primary_category="cs.CV", categories=["cs.CV"],
        ingested_domain=domain,
    )


def _setup_chroma(tmp_path):
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    sections_p1 = [
        ("Abstract", "Vision transformer for image classification with self-attention. " * 6),
        ("Method", "Self-attention mechanism over image patches with positional encoding. " * 6),
    ]
    sections_p2 = [
        ("Abstract", "Reinforcement learning policy gradients for continuous control. " * 6),
        ("Method", "Proximal policy optimization with clipped surrogate objective. " * 6),
    ]
    chunks = chunk_paper(make_paper("p1", "ViT", "Computer Vision"), sections_p1, 300, 50)
    chunks += chunk_paper(make_paper("p2", "PPO", "Reinforcement Learning"), sections_p2, 300, 50)
    store.add_chunks(chunks)
    return store


def _make_pipeline(tmp_path, config="hybrid_rerank"):
    chroma = _setup_chroma(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    return RetrievalPipeline(
        config=config, chroma=chroma, bm25=bm25,
        reranker=FakeReranker(),
    )


def test_system_prompt_mentions_citation_format():
    assert "[" in SYSTEM_PROMPT and "]" in SYSTEM_PROMPT
    assert "citation" in SYSTEM_PROMPT.lower()


def test_system_prompt_includes_no_answer_marker():
    assert NO_ANSWER_MARKER in SYSTEM_PROMPT


def test_format_citation_block_includes_metadata():
    c = Citation(
        number=1, chunk_id="c1", arxiv_id="2401.1",
        paper_title="ViT", paper_authors=["Alice", "Bob"],
        section="Method", abs_url="http://x", pdf_url="http://y",
        text="Self-attention mechanism.", score=0.9,
    )
    block = format_citation_block(c)
    assert "[1]" in block and "ViT" in block
    assert "Method" in block
    assert "Self-attention mechanism." in block
    assert "Alice et al." in block


def test_format_citation_block_truncates_long_text():
    c = Citation(
        number=1, chunk_id="c1", arxiv_id="x",
        paper_title="T", paper_authors=["A"],
        section="S", abs_url="u", pdf_url="u",
        text="word " * 1000,
    )
    block = format_citation_block(c, max_chars=200)
    assert "[...]" in block
    assert len(block) < 500


def test_build_user_prompt_with_citations():
    c1 = Citation(number=1, chunk_id="c1", arxiv_id="x",
                  paper_title="T1", paper_authors=["A"], section="S",
                  abs_url="u", pdf_url="u", text="content one")
    c2 = Citation(number=2, chunk_id="c2", arxiv_id="y",
                  paper_title="T2", paper_authors=["B"], section="S",
                  abs_url="u", pdf_url="u", text="content two")
    prompt = build_user_prompt("Qu'est-ce que X ?", [c1, c2])
    assert "Qu'est-ce que X ?" in prompt
    assert "[1]" in prompt and "[2]" in prompt
    assert "content one" in prompt and "content two" in prompt


def test_build_user_prompt_empty_citations():
    prompt = build_user_prompt("Qu'est-ce que X ?", [])
    assert "Qu'est-ce que X ?" in prompt
    assert "aucun passage" in prompt.lower()


def test_extract_simple_citations():
    assert extract_citation_numbers("This is supported by [1] and also [2].") == [1, 2]


def test_extract_grouped_citations():
    assert extract_citation_numbers("Both [1, 2] confirm this.") == [1, 2]


def test_extract_adjacent_citations():
    assert extract_citation_numbers("Voir [1][2][3].") == [1, 2, 3]


def test_extract_dedupes():
    assert extract_citation_numbers("[1] said X, then [1] again, also [2].") == [1, 2]


def test_extract_no_citations():
    assert extract_citation_numbers("Aucune citation ici.") == []


def test_extract_ignores_non_numeric_brackets():
    assert extract_citation_numbers("[note] and [TODO].") == []


def _make_citations():
    return [
        Citation(number=1, chunk_id="c1", arxiv_id="2401.1",
                 paper_title="T1", paper_authors=["A"], section="Method",
                 abs_url="https://arxiv.org/abs/2401.1",
                 pdf_url="https://arxiv.org/pdf/2401.1", text="t1"),
        Citation(number=2, chunk_id="c2", arxiv_id="2401.2",
                 paper_title="T2", paper_authors=["B"], section="Method",
                 abs_url="https://arxiv.org/abs/2401.2",
                 pdf_url="https://arxiv.org/pdf/2401.2", text="t2"),
    ]


def test_linkify_simple():
    cits = _make_citations()
    out = linkify_citations("Confirmé par [1].", cits)
    assert "[[1]](https://arxiv.org/abs/2401.1)" in out


def test_linkify_grouped():
    cits = _make_citations()
    out = linkify_citations("Confirmé par [1, 2].", cits)
    assert "[[1]](https://arxiv.org/abs/2401.1)" in out
    assert "[[2]](https://arxiv.org/abs/2401.2)" in out


def test_linkify_unknown_number_kept_as_text():
    cits = _make_citations()
    out = linkify_citations("Voir [99] pour les détails.", cits)
    assert "[99]" in out
    assert "[[99]]" not in out


def test_linkify_no_url_keeps_text():
    cits = [Citation(number=1, chunk_id="c1", arxiv_id="x",
                     paper_title="T", paper_authors=["A"], section="S",
                     abs_url="", pdf_url="", text="t")]
    out = linkify_citations("Voir [1].", cits)
    assert "[1]" in out and "[[1]]" not in out


def test_dedup_limits_per_paper():
    def mk(chunk_id, arxiv_id, score):
        return RetrievalResult(
            chunk_id=chunk_id, text="t",
            metadata={"arxiv_id": arxiv_id}, score=score,
        )
    rr = [
        mk("c1a", "p1", 0.9), mk("c1b", "p1", 0.8),
        mk("c1c", "p1", 0.7),
        mk("c2a", "p2", 0.6), mk("c2b", "p2", 0.5),
    ]
    out = deduplicate_chunks_by_paper(rr, max_per_paper=2)
    chunk_ids = [r.chunk_id for r in out]
    assert "c1c" not in chunk_ids
    assert len([r for r in out if r.metadata["arxiv_id"] == "p1"]) == 2
    assert len([r for r in out if r.metadata["arxiv_id"] == "p2"]) == 2


def test_dedup_preserves_order():
    def mk(chunk_id, arxiv_id):
        return RetrievalResult(chunk_id=chunk_id, text="t",
                               metadata={"arxiv_id": arxiv_id}, score=0)
    rr = [mk("a", "p1"), mk("b", "p2"), mk("c", "p1"), mk("d", "p2")]
    out = deduplicate_chunks_by_paper(rr, max_per_paper=1)
    assert [r.chunk_id for r in out] == ["a", "b"]


def test_generator_returns_rag_answer(tmp_path: Path):
    pipeline = _make_pipeline(tmp_path)
    fake_llm = FakeLLM(response="La self-attention est un mécanisme clé [1][2].")
    gen = RAGGenerator(retrieval_pipeline=pipeline, llm=fake_llm)

    answer = gen.answer("Qu'est-ce que la self-attention ?")
    assert isinstance(answer, RAGAnswer)
    assert answer.question == "Qu'est-ce que la self-attention ?"
    assert "[1]" in answer.answer
    assert len(answer.citations) > 0
    assert answer.no_answer is False


def test_generator_extracts_used_citations(tmp_path: Path):
    pipeline = _make_pipeline(tmp_path)
    fake_llm = FakeLLM(response="Citation [1] utilisée seule ici.")
    gen = RAGGenerator(retrieval_pipeline=pipeline, llm=fake_llm)

    answer = gen.answer("query")
    assert answer.used_citation_numbers == [1]
    used = answer.used_citations
    assert len(used) == 1
    assert used[0].number == 1


def test_generator_linkifies_answer(tmp_path: Path):
    pipeline = _make_pipeline(tmp_path)
    fake_llm = FakeLLM(response="Confirmé [1].")
    gen = RAGGenerator(retrieval_pipeline=pipeline, llm=fake_llm)

    answer = gen.answer("query")
    assert "[[1]]" in answer.answer_with_links
    assert "arxiv" in answer.answer_with_links.lower()


def test_generator_handles_no_answer_marker(tmp_path: Path):
    pipeline = _make_pipeline(tmp_path)
    fake_llm = FakeLLM(response=NO_ANSWER_MARKER)
    gen = RAGGenerator(retrieval_pipeline=pipeline, llm=fake_llm)

    answer = gen.answer("Unrelated question?")
    assert answer.no_answer is True
    assert answer.answer_with_links == NO_ANSWER_MARKER


def test_generator_handles_empty_retrieval(tmp_path: Path):
    # Quand la recherche ne renvoie rien, le LLM ne doit pas être appelé.
    pipeline = _make_pipeline(tmp_path)
    fake_llm = FakeLLM(response="ne doit pas être appelé")
    gen = RAGGenerator(retrieval_pipeline=pipeline, llm=fake_llm)

    answer = gen.answer(
        "any", domain="Computer Vision", section="NonExistent",
    )
    assert answer.no_answer is True
    assert answer.citations == []
    assert len(fake_llm.calls) == 0


def test_generator_passes_correct_prompts_to_llm(tmp_path: Path):
    pipeline = _make_pipeline(tmp_path)
    fake_llm = FakeLLM(response="[1]")
    gen = RAGGenerator(retrieval_pipeline=pipeline, llm=fake_llm)

    gen.answer("Qu'est-ce que l'attention ?")
    assert len(fake_llm.calls) == 1
    call = fake_llm.calls[0]
    assert "citation" in call["system"].lower()
    assert "Qu'est-ce que l'attention ?" in call["user"]
    assert "[1]" in call["user"]


def test_generator_handles_llm_exception(tmp_path: Path):
    # Un plantage LLM doit produire une réponse dégradée, pas une erreur bloquante.
    pipeline = _make_pipeline(tmp_path)

    class CrashingLLM:
        def complete(self, system, user, temperature=0.1, max_tokens=1024):
            raise RuntimeError("API indisponible")

    gen = RAGGenerator(retrieval_pipeline=pipeline, llm=CrashingLLM())
    answer = gen.answer("query")
    assert answer.no_answer is True
    assert "erreur" in answer.answer.lower()
    assert len(answer.citations) > 0


def test_generator_records_latency(tmp_path: Path):
    pipeline = _make_pipeline(tmp_path)
    fake_llm = FakeLLM(response="ok [1]")
    gen = RAGGenerator(retrieval_pipeline=pipeline, llm=fake_llm)

    answer = gen.answer("query")
    assert answer.latency_ms > 0


def test_generator_respects_domain_filter(tmp_path: Path):
    pipeline = _make_pipeline(tmp_path)
    fake_llm = FakeLLM(response="[1]")
    gen = RAGGenerator(retrieval_pipeline=pipeline, llm=fake_llm)

    answer = gen.answer("query", domain="Computer Vision")
    for c in answer.citations:
        assert c.arxiv_id == "p1"


def test_generator_dedup_max_per_paper(tmp_path: Path):
    pipeline = _make_pipeline(tmp_path)
    fake_llm = FakeLLM(response="[1]")
    gen = RAGGenerator(
        retrieval_pipeline=pipeline, llm=fake_llm,
        n_context_chunks=10, max_chunks_per_paper=1,
    )

    answer = gen.answer("query")
    arxiv_ids = [c.arxiv_id for c in answer.citations]
    assert len(arxiv_ids) == len(set(arxiv_ids))


def test_generator_citation_numbering_starts_at_1(tmp_path: Path):
    pipeline = _make_pipeline(tmp_path)
    fake_llm = FakeLLM(response="[1]")
    gen = RAGGenerator(retrieval_pipeline=pipeline, llm=fake_llm)

    answer = gen.answer("query")
    numbers = [c.number for c in answer.citations]
    assert numbers[0] == 1
    assert numbers == list(range(1, len(numbers) + 1))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
