# Tests unitaires du module d'évaluation.
#
# RAGAS lui-même n'est pas lancé ici (cela demanderait des appels LLM réels).
# On vérifie l'orchestration : chargement du dataset, construction du dataset HF
# et chaînage avec notre pipeline RAG.
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.evaluation.dataset import ReferenceQuestion, load_reference_dataset
from src.evaluation.ragas_runner import build_ragas_dataset, generate_rag_outputs
from src.indexing.chunker import chunk_paper
from src.indexing.vector_store import ChromaStore
from src.retrieval.bm25_index import BM25Index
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
    def __init__(self, response="Réponse simulée [1]."):
        self.response = response

    def complete(self, system, user, temperature=0.1, max_tokens=1024):
        return self.response


def make_paper(arxiv_id="2401.00001v1", title="Test", domain="Computer Vision") -> Paper:
    now = datetime.now(timezone.utc)
    return Paper(
        arxiv_id=arxiv_id, title=title,
        authors=["A"], abstract="x", published=now, updated=now,
        pdf_url="x", abs_url="x", primary_category="cs.CV",
        categories=["cs.CV"], ingested_domain=domain,
    )


def _setup_chroma(tmp_path):
    store = ChromaStore(persist_dir=tmp_path / "chroma", embedder=FakeEmbedder())
    chunks = chunk_paper(
        make_paper("p1"),
        [("Abstract", "Vision transformer self-attention. " * 8)],
        300, 50,
    )
    store.add_chunks(chunks)
    return store


def test_reference_question_minimal():
    q = ReferenceQuestion(question="Q?", ground_truth="A.")
    assert q.question == "Q?"
    assert q.ground_truth == "A."
    assert q.ground_truth_arxiv_ids == []
    assert q.domain is None


def test_reference_question_full():
    q = ReferenceQuestion(
        question="Q?", ground_truth="A.",
        ground_truth_arxiv_ids=["2401.1"],
        domain="NLP", difficulty="hard",
    )
    assert q.domain == "NLP"
    assert q.difficulty == "hard"


def test_reference_question_rejects_empty_ground_truth():
    with pytest.raises(ValueError):
        ReferenceQuestion(question="Q?", ground_truth="")


def test_load_dataset_from_dict_format(tmp_path: Path):
    path = tmp_path / "qa.json"
    data = {"questions": [
        {"question": "Q1?", "ground_truth": "A1."},
        {"question": "Q2?", "ground_truth": "A2.", "domain": "NLP"},
    ]}
    path.write_text(json.dumps(data), encoding="utf-8")
    qs = load_reference_dataset(path)
    assert len(qs) == 2
    assert qs[1].domain == "NLP"


def test_load_dataset_from_list_format(tmp_path: Path):
    # Les tableaux JSON simples sont aussi acceptés.
    path = tmp_path / "qa.json"
    data = [{"question": "Q?", "ground_truth": "A."}]
    path.write_text(json.dumps(data), encoding="utf-8")
    qs = load_reference_dataset(path)
    assert len(qs) == 1


def test_load_dataset_with_limit(tmp_path: Path):
    path = tmp_path / "qa.json"
    data = {"questions": [
        {"question": f"Q{i}?", "ground_truth": "A."} for i in range(5)
    ]}
    path.write_text(json.dumps(data), encoding="utf-8")
    qs = load_reference_dataset(path, limit=3)
    assert len(qs) == 3


def test_load_dataset_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_reference_dataset(tmp_path / "nope.json")


def test_load_default_dataset_works():
    # Le dataset livré avec le projet doit rester valide.
    qs = load_reference_dataset()
    assert len(qs) >= 1
    assert all(q.question for q in qs)


def test_generate_rag_outputs(tmp_path: Path):
    chroma = _setup_chroma(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    questions = [
        ReferenceQuestion(question="Qu'est-ce que l'attention ?", ground_truth="Un mécanisme."),
        ReferenceQuestion(question="Qu'est-ce que ViT ?", ground_truth="Vision Transformer."),
    ]

    answers = generate_rag_outputs(
        questions, config="hybrid", chroma=chroma, bm25=bm25, llm=FakeLLM(),
    )

    assert len(answers) == 2
    assert answers[0].question == "Qu'est-ce que l'attention ?"
    assert all(len(a.citations) > 0 for a in answers)


def test_generate_rag_outputs_with_rerank(tmp_path: Path):
    chroma = _setup_chroma(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    questions = [ReferenceQuestion(question="vision", ground_truth="g.")]

    answers = generate_rag_outputs(
        questions, config="hybrid_rerank",
        chroma=chroma, bm25=bm25, reranker=FakeReranker(), llm=FakeLLM(),
    )

    assert len(answers) == 1
    assert len(answers[0].citations) > 0


def test_build_ragas_dataset_basic(tmp_path: Path):
    chroma = _setup_chroma(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    questions = [ReferenceQuestion(question="Q?", ground_truth="A.")]
    answers = generate_rag_outputs(
        questions, config="hybrid", chroma=chroma, bm25=bm25, llm=FakeLLM(),
    )

    ds = build_ragas_dataset(questions, answers)
    cols = set(ds.column_names)
    assert {"question", "answer", "contexts", "ground_truth"}.issubset(cols)
    assert len(ds) == 1
    row = ds[0]
    assert row["question"] == "Q?"
    assert row["ground_truth"] == "A."
    assert isinstance(row["contexts"], list)
    assert len(row["contexts"]) > 0


def test_build_ragas_dataset_mismatched_lengths_raises(tmp_path: Path):
    chroma = _setup_chroma(tmp_path)
    bm25 = BM25Index.from_chroma(chroma)
    qs = [ReferenceQuestion(question="Q1?", ground_truth="A.")]
    with pytest.raises(ValueError, match="Incohérence"):
        build_ragas_dataset(qs, [])


def test_build_ragas_dataset_handles_empty_contexts(tmp_path: Path):
    # RAGAS refuse les listes de contextes vides, donc on met un placeholder.
    from src.generation.models import RAGAnswer
    qs = [ReferenceQuestion(question="Q?", ground_truth="A.")]
    answers = [RAGAnswer(
        question="Q?", answer="A", answer_with_links="A",
        citations=[], used_citation_numbers=[], no_answer=True,
    )]
    ds = build_ragas_dataset(qs, answers)
    assert ds[0]["contexts"] == [""]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
