# Adaptateur RAGAS pour évaluer une configuration sur un jeu de référence.
#
# La génération et le scoring sont séparés. Cela permet de tester la génération
# sans dépendre de RAGAS et de réévaluer les mêmes réponses avec d'autres métriques.
from __future__ import annotations

import logging
import math
import warnings
from typing import Optional

from src.config import settings
from src.evaluation.dataset import ReferenceQuestion
from src.generation.generator import RAGGenerator
from src.generation.llm_client import LLMClient
from src.generation.models import RAGAnswer
from src.indexing.vector_store import ChromaStore
from src.retrieval.bm25_index import BM25Index
from src.retrieval.pipeline import RetrievalPipeline
from src.retrieval.reranker import Reranker

logger = logging.getLogger(__name__)


def _mean_metric_values(values) -> float:
    # RAGAS renvoie une liste de scores par ligne. On calcule une moyenne robuste
    # en ignorant les NaN, plutôt que de convertir directement la liste en float.
    if not isinstance(values, (list, tuple)):
        try:
            return float(values)
        except (TypeError, ValueError):
            return float("nan")

    clean_values: list[float] = []
    for value in values:
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isnan(score):
            clean_values.append(score)

    if not clean_values:
        return float("nan")
    return sum(clean_values) / len(clean_values)


def generate_rag_outputs(
    questions: list[ReferenceQuestion],
    config: str = "hybrid_rerank",
    chroma: Optional[ChromaStore] = None,
    bm25: Optional[BM25Index] = None,
    reranker: Optional[Reranker] = None,
    llm: Optional[LLMClient] = None,
) -> list[RAGAnswer]:
    # Lance le pipeline RAG sur chaque question et renvoie les réponses.
    chroma = chroma or ChromaStore()
    bm25 = bm25 or BM25Index.from_chroma(chroma)
    pipeline = RetrievalPipeline(
        config=config, chroma=chroma, bm25=bm25, reranker=reranker,
    )
    generator = RAGGenerator(retrieval_pipeline=pipeline, llm=llm)

    answers: list[RAGAnswer] = []
    for i, q in enumerate(questions, 1):
        logger.info("[%d/%d] %s", i, len(questions), q.question[:60])
        ans = generator.answer(q.question, domain=q.domain)
        answers.append(ans)
    return answers


def build_ragas_dataset(
    questions: list[ReferenceQuestion],
    rag_answers: list[RAGAnswer],
):
    # Construit le Dataset HuggingFace attendu par RAGAS.
    #
    #     RAGAS attend quatre colonnes:
    #         - question
    #         - answer       (la réponse du système)
    #         - contexts     (liste des passages fournis au LLM)
    #         - ground_truth
    #
    from datasets import Dataset

    if len(questions) != len(rag_answers):
        raise ValueError(
            f"Incohérence : {len(questions)} questions pour "
            f"{len(rag_answers)} réponses"
        )

    rows = []
    for q, a in zip(questions, rag_answers):
        rows.append({
            "question": q.question,
            "answer": a.answer or "",
            # On transmet tous les passages montrés au LLM, pas seulement ceux cités.
            # Une liste vide est invalide pour RAGAS, donc on utilise [""].
            "contexts": [c.text for c in a.citations] or [""],
            "ground_truth": q.ground_truth,
        })
    return Dataset.from_list(rows)


def get_default_metrics():
    # Renvoie les quatre métriques RAGAS standard.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    # Avec ChatMistralAI, plusieurs générations parallèles pour answer_relevancy
    # déclenchent parfois un bug LangChain (`dict += dict`) pendant l'agrégation
    # de l'usage token. Une seule génération rend le benchmark rapide et stable.
    answer_relevancy.strictness = 1
    return [faithfulness, answer_relevancy, context_precision, context_recall]


def _build_ragas_llm():
    from langchain_mistralai import ChatMistralAI
    from ragas.llms import LangchainLLMWrapper

    chat = ChatMistralAI(
        model=settings.mistral_model,
        api_key=settings.mistral_api_key,
        temperature=0.0,
    )
    return LangchainLLMWrapper(chat)


def _build_ragas_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    hf = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return LangchainEmbeddingsWrapper(hf)


def run_ragas_evaluation(
    questions: list[ReferenceQuestion],
    rag_answers: list[RAGAnswer],
    metrics: Optional[list] = None,
    timeout_seconds: int = 45,
    max_workers: int = 4,
) -> dict[str, float]:
    # Note les tuples (question, answer, contexts, ground_truth) avec RAGAS.
    #
    #     Renvoie un dict {nom_métrique: score_moyen}. Une métrique qui échoue sur une
    #     ligne renvoie NaN, car on garde raise_exceptions=False.
    #
    from ragas import evaluate
    from ragas.run_config import RunConfig

    metrics = metrics or get_default_metrics()
    dataset = build_ragas_dataset(questions, rag_answers)
    run_config = RunConfig(
        timeout=timeout_seconds,
        max_retries=1,
        max_wait=5,
        max_workers=max_workers,
    )

    logger.info(
        "RAGAS lancé sur %d exemples avec %d métriques...",
        len(dataset), len(metrics),
    )

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=_build_ragas_llm(),
        embeddings=_build_ragas_embeddings(),
        run_config=run_config,
        raise_exceptions=False,
    )

    scores: dict[str, float] = {}
    for m in metrics:
        try:
            scores[m.name] = _mean_metric_values(result[m.name])
        except (KeyError, TypeError, ValueError):
            scores[m.name] = float("nan")
    return scores
