# Benchmark de plusieurs configurations de recherche sur un jeu de référence.
#
# CLI:
#     python -m src.evaluation.benchmark
#     python -m src.evaluation.benchmark --configs semantic hybrid hybrid_rerank --limit 50
#     python -m src.evaluation.benchmark --skip-ragas
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.config import PROJECT_ROOT
from src.evaluation.dataset import (
    REFERENCE_DATASET_PATH,
    ReferenceQuestion,
    load_reference_dataset,
)
from src.evaluation.ragas_runner import (
    generate_rag_outputs,
    run_ragas_evaluation,
)
from src.indexing.vector_store import ChromaStore
from src.retrieval.bm25_index import BM25Index
from src.retrieval.pipeline import CONFIGS

logger = logging.getLogger(__name__)

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
LATEST_RESULTS_PATH = RESULTS_DIR / "latest.json"
DEFAULT_QUICK_LIMIT = 2
DEFAULT_QUICK_CONFIGS = ["hybrid_rerank"]
FULL_CONFIGS = ["semantic", "hybrid", "hybrid_rerank"]


def configure_third_party_logs(verbose: bool = False) -> None:
    # Réduit le bruit des bibliothèques ML pendant les benchmarks.
    if verbose:
        return
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    for name in ("transformers", "sentence_transformers", "huggingface_hub"):
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        from transformers import logging as transformers_logging
        transformers_logging.set_verbosity_error()
    except Exception:
        pass


def benchmark(
    configs: list[str],
    questions: list[ReferenceQuestion],
    output_dir: Optional[Path] = None,
    run_ragas: bool = True,
    ragas_timeout: int = 45,
    ragas_workers: int = 4,
) -> dict:
    # Lance le benchmark complet: génération des réponses puis scoring.
    #
    #     Un seul ChromaStore et un seul index BM25 sont réutilisés entre les
    #     configurations pour éviter le travail redondant.
    #
    chroma = ChromaStore()
    if chroma.count() == 0:
        raise RuntimeError(
            "ChromaDB est vide. Lancez d'abord l'ingestion puis l'indexation."
        )
    bm25 = BM25Index.from_chroma(chroma)

    needs_rerank = any(CONFIGS[c]["rerank"] for c in configs)
    reranker = None
    if needs_rerank:
        from src.retrieval.reranker import Reranker
        reranker = Reranker.get()

    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    overall = {
        "timestamp": timestamp,
        "n_questions": len(questions),
        "configs_evaluated": configs,
        "results": {},
    }

    for cfg in configs:
        print(f"\n{'='*70}\nÉvaluation : {cfg}\n{'='*70}")

        print(f"  [1/2] Génération des réponses RAG ({len(questions)} questions)...")
        t_start = time.perf_counter()
        rag_answers = generate_rag_outputs(
            questions, config=cfg, chroma=chroma, bm25=bm25, reranker=reranker,
        )
        gen_time = time.perf_counter() - t_start
        avg_latency = sum(a.latency_ms for a in rag_answers) / max(len(rag_answers), 1)
        no_answer_rate = sum(1 for a in rag_answers if a.no_answer) / max(len(rag_answers), 1)
        print(
            f"        {len(rag_answers)} réponses en {gen_time:.1f}s "
            f"(latence moyenne {avg_latency:.0f} ms, "
            f"taux sans réponse {no_answer_rate * 100:.0f}%)"
        )

        t_start = time.perf_counter()
        if run_ragas:
            print("  [2/2] Scoring avec RAGAS (mode rapide, timeout limité)...")
            try:
                scores = run_ragas_evaluation(
                    questions,
                    rag_answers,
                    timeout_seconds=ragas_timeout,
                    max_workers=ragas_workers,
                )
            except Exception as e:
                logger.exception("Échec RAGAS pour la config %s : %s", cfg, e)
                scores = {"error": str(e)}
            ragas_time = time.perf_counter() - t_start

            print("        Scores :")
            for k, v in scores.items():
                if isinstance(v, float):
                    print(f"          {k:<22} : {v:.4f}")
                else:
                    print(f"          {k:<22} : {v}")

            numeric_scores = [v for v in scores.values() if isinstance(v, float)]
            if numeric_scores and all(math.isnan(v) for v in numeric_scores):
                print(
                    "        RAGAS n'a renvoyé que des NaN. Le scoring juge a "
                    "probablement échoué ou expiré."
                )
        else:
            print("  [2/2] Scoring RAGAS ignoré (--skip-ragas).")
            scores = {}
            ragas_time = 0.0

        overall["results"][cfg] = {
            "scores": scores,
            "avg_latency_ms": avg_latency,
            "no_answer_rate": no_answer_rate,
            "generation_time_s": gen_time,
            "ragas_time_s": ragas_time,
            "per_question": [
                {
                    "question": q.question,
                    "answer": a.answer,
                    "n_citations": len(a.citations),
                    "used_citations": a.used_citation_numbers,
                    "no_answer": a.no_answer,
                    "latency_ms": a.latency_ms,
                }
                for q, a in zip(questions, rag_answers)
            ],
        }

    if output_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = RESULTS_DIR / f"run_{ts}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2, ensure_ascii=False)

    # Maintient un pointeur latest.json pour que l'interface retrouve le dernier run.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LATEST_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2, ensure_ascii=False)

    print(f"\nBenchmark terminé. Résultats : {results_path}")
    return overall


def print_summary_table(results: dict) -> None:
    configs = list(results["results"].keys())
    if not configs:
        print("Aucun résultat.")
        return

    first_scores = results["results"][configs[0]]["scores"]
    metrics = [k for k, v in first_scores.items() if isinstance(v, float)]

    if not metrics:
        print("Aucune métrique numérique à afficher (le scoring a peut-être échoué).")
        return

    col_w = 22
    header = f"{'Métrique':<{col_w}}" + "".join(f"{c:>{col_w}}" for c in configs)
    print("\n" + header)
    print("-" * len(header))

    for m in metrics:
        row = f"{m:<{col_w}}"
        for c in configs:
            val = results["results"][c]["scores"].get(m, "-")
            row += f"{val:>{col_w}.4f}" if isinstance(val, float) else f"{val:>{col_w}}"
        print(row)

    print("-" * len(header))
    row = f"{'avg_latency_ms':<{col_w}}"
    for c in configs:
        val = results["results"][c]["avg_latency_ms"]
        row += f"{val:>{col_w}.0f}"
    print(row)


def main():
    parser = argparse.ArgumentParser(
        description="Évalue des configurations RAG avec RAGAS.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=DEFAULT_QUICK_CONFIGS,
        choices=list(CONFIGS.keys()),
        help=(
            "Configurations à évaluer. Défaut rapide : hybrid_rerank. "
            "Pour comparer : semantic hybrid hybrid_rerank."
        ),
    )
    parser.add_argument(
        "--dataset",
        default=str(REFERENCE_DATASET_PATH),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_QUICK_LIMIT,
        help="Limite à N questions. Défaut rapide : 2. Utilisez --limit 50 pour tout le jeu fourni.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Dossier de sortie (défaut : eval/results/run_TIMESTAMP/).",
    )
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Génère les réponses et citations sans lancer le scoring RAGAS.",
    )
    parser.add_argument(
        "--ragas-timeout",
        type=int,
        default=45,
        help="Timeout RAGAS par job, en secondes (défaut : 45).",
    )
    parser.add_argument(
        "--ragas-workers",
        type=int,
        default=4,
        help="Nombre de jobs RAGAS en parallèle (défaut : 4).",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    configure_third_party_logs(verbose=args.verbose)

    try:
        questions = load_reference_dataset(args.dataset, limit=args.limit)
        if not questions:
            print("Jeu de données vide. Remplissez eval/reference_qa.json (voir eval/README.md).")
            sys.exit(1)

        results = benchmark(
            configs=args.configs,
            questions=questions,
            output_dir=Path(args.output) if args.output else None,
            run_ragas=not args.skip_ragas,
            ragas_timeout=args.ragas_timeout,
            ragas_workers=args.ragas_workers,
        )
        print_summary_table(results)
    except KeyboardInterrupt:
        print("\nInterrompu.")
        sys.exit(130)
    except Exception as e:
        logger.exception("Échec : %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
