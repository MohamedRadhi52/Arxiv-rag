# Générateur RAG de bout en bout.
#
# Chaîne complète :
#     question
#     -> RetrievalPipeline (candidats top_k)
#     -> liste de citations numérotées [1], [2], ...
#     -> prompt structuré
#     -> LLM
#     -> post-traitement (liens sur les citations [n])
#     -> RAGAnswer
from __future__ import annotations

import logging
import re
import time
from typing import Optional

from src.generation.llm_client import LLMClient, MistralClient
from src.generation.models import Citation, RAGAnswer
from src.generation.prompts import (
    NO_ANSWER_MARKER,
    SYSTEM_PROMPT,
    build_user_prompt,
)
from src.indexing.vector_store import ChromaStore
from src.retrieval.bm25_index import BM25Index
from src.retrieval.models import RetrievalResult
from src.retrieval.pipeline import RetrievalPipeline
from src.retrieval.reranker import Reranker

logger = logging.getLogger(__name__)


# Repère [n] et [n, m]. Pour les groupes comme [1, 2], on capture l'intérieur
# puis on découpe sur les virgules.
_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_citation_numbers(answer_text: str) -> list[int]:
    # Renvoie les numéros de citations utilisés dans `answer_text`.
    numbers: list[int] = []
    seen: set[int] = set()
    for m in _CITATION_RE.finditer(answer_text):
        for part in m.group(1).split(","):
            part = part.strip()
            if part.isdigit():
                n = int(part)
                if n not in seen:
                    seen.add(n)
                    numbers.append(n)
    return numbers


def linkify_citations(answer_text: str, citations: list[Citation]) -> str:
    # Remplace les marqueurs [n] par des liens Markdown vers arXiv.
    by_number = {c.number: c for c in citations}

    def repl(m: re.Match) -> str:
        parts = [p.strip() for p in m.group(1).split(",")]
        out = []
        for p in parts:
            if not p.isdigit():
                continue
            n = int(p)
            c = by_number.get(n)
            if c is None or not c.abs_url:
                # Garde la citation en texte simple si l'URL manque.
                out.append(f"[{n}]")
            else:
                out.append(f"[[{n}]]({c.abs_url})")
        return " ".join(out)

    return _CITATION_RE.sub(repl, answer_text)


def deduplicate_chunks_by_paper(
    results: list[RetrievalResult],
    max_per_paper: int = 2,
) -> list[RetrievalResult]:
    # Limite le nombre de passages venant du même article.
    #
    #     Sinon, un article très bien classé peut monopoliser tout le contexte LLM.
    #
    counts: dict[str, int] = {}
    out: list[RetrievalResult] = []
    for r in results:
        arxiv_id = r.metadata.get("arxiv_id", r.chunk_id)
        if counts.get(arxiv_id, 0) >= max_per_paper:
            continue
        counts[arxiv_id] = counts.get(arxiv_id, 0) + 1
        out.append(r)
    return out


class RAGGenerator:
    # Relie la recherche au LLM.
    #
    #     Exemple:
    #         gen = RAGGenerator()
    #         ans = gen.answer("Quel est le principe de ViCrop-Det ?", domain="Computer Vision")
    #
    #     Pour les tests, on peut injecter un faux LLM:
    #         gen = RAGGenerator(llm=FakeLLM(...), retrieval_pipeline=my_pipe)
    #

    def __init__(
        self,
        retrieval_pipeline: Optional[RetrievalPipeline] = None,
        llm: Optional[LLMClient] = None,
        config: str = "hybrid_rerank",
        chroma: Optional[ChromaStore] = None,
        bm25: Optional[BM25Index] = None,
        reranker: Optional[Reranker] = None,
        n_context_chunks: int = 5,
        max_chunks_per_paper: int = 2,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ):
        if retrieval_pipeline is not None:
            self.retrieval = retrieval_pipeline
            self.config = retrieval_pipeline.config
        else:
            self.retrieval = RetrievalPipeline(
                config=config, chroma=chroma, bm25=bm25, reranker=reranker,
            )
            self.config = config

        # Le LLM est chargé à la demande, donc les tests avec faux pipeline ne
        # déclenchent pas l'initialisation du client Mistral.
        self._llm = llm
        self.n_context_chunks = n_context_chunks
        self.max_chunks_per_paper = max_chunks_per_paper
        self.temperature = temperature
        self.max_tokens = max_tokens

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = MistralClient()
        return self._llm

    def answer(
        self,
        question: str,
        domain: Optional[str] = None,
        section: Optional[str] = None,
    ) -> RAGAnswer:
        t_start = time.perf_counter()

        # 1. Recherche, dédoublonnage par article, puis top n_context_chunks.
        retrieve_n = max(self.n_context_chunks * self.max_chunks_per_paper, 10)
        results = self.retrieval.retrieve(
            question, top_k=retrieve_n, domain=domain, section=section,
        )
        results = deduplicate_chunks_by_paper(results, self.max_chunks_per_paper)
        results = results[: self.n_context_chunks]

        # 2. Construction de la liste de citations numérotées.
        citations = [
            Citation.from_retrieval_result(i, r)
            for i, r in enumerate(results, start=1)
        ]

        # 3. Si la recherche ne renvoie rien, inutile d'appeler le LLM.
        if not citations:
            latency_ms = (time.perf_counter() - t_start) * 1000
            return RAGAnswer(
                question=question,
                answer=NO_ANSWER_MARKER,
                answer_with_links=NO_ANSWER_MARKER,
                citations=[],
                used_citation_numbers=[],
                latency_ms=latency_ms,
                config=self.config,
                domain=domain,
                no_answer=True,
            )

        # 4. Appel LLM. En cas d'erreur, on renvoie une réponse dégradée.
        user_prompt = build_user_prompt(question, citations)
        try:
            raw_answer = self.llm.complete(
                system=SYSTEM_PROMPT,
                user=user_prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except Exception as e:
            logger.exception("Échec de l'appel LLM : %s", e)
            latency_ms = (time.perf_counter() - t_start) * 1000
            degraded_answer = f"[Erreur LLM : {type(e).__name__}]"
            return RAGAnswer(
                question=question,
                answer=degraded_answer,
                answer_with_links=degraded_answer,
                citations=citations,
                used_citation_numbers=[],
                latency_ms=latency_ms,
                config=self.config,
                domain=domain,
                no_answer=True,
            )

        # 5. Post-traitement : réponse absente et liens de citations.
        raw_answer = (raw_answer or "").strip()
        used_numbers = extract_citation_numbers(raw_answer)
        no_answer = NO_ANSWER_MARKER.lower() in raw_answer.lower() or not raw_answer
        answer_with_links = (
            linkify_citations(raw_answer, citations) if not no_answer else raw_answer
        )

        latency_ms = (time.perf_counter() - t_start) * 1000
        return RAGAnswer(
            question=question,
            answer=raw_answer,
            answer_with_links=answer_with_links,
            citations=citations,
            used_citation_numbers=used_numbers,
            latency_ms=latency_ms,
            config=self.config,
            domain=domain,
            no_answer=no_answer,
        )
