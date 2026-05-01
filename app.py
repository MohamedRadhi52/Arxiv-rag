# Interface Streamlit de l'assistant RAG arXiv.
#
# Trois onglets:
#     Chat        - poser des questions aux articles indexés
#     Ingestion   - lancer l'ingestion et l'indexation depuis l'interface
#     Évaluation  - consulter le dernier benchmark RAGAS
from __future__ import annotations

import json
import time

import streamlit as st

from src.config import ARXIV_DOMAINS, settings


DOMAIN_LABELS = {
    "Computer Vision": "Vision par ordinateur",
    "Natural Language Processing": "Traitement du langage naturel",
    "Reinforcement Learning": "Apprentissage par renforcement",
    "Machine Learning": "Apprentissage automatique",
    "Artificial Intelligence": "Intelligence artificielle",
    "Robotics": "Robotique",
    "Information Retrieval": "Recherche d'information",
}

STRATEGY_LABELS = {
    "hybrid_rerank": "Hybride + reranking (recommandé)",
    "hybrid": "Hybride rapide",
    "semantic": "Sémantique",
    "bm25": "Lexical BM25",
}

METRIC_LABELS = {
    "faithfulness": "Fidélité aux sources",
    "answer_relevancy": "Pertinence de la réponse",
    "context_precision": "Précision du contexte",
    "context_recall": "Rappel du contexte",
    "avg_latency_ms": "Latence moyenne (ms)",
    "no_answer_rate": "Taux sans réponse",
}


st.set_page_config(
    page_title="Assistant RAG arXiv",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_chroma_store():
    from src.indexing.vector_store import ChromaStore
    return ChromaStore()


@st.cache_resource
def get_retrieval_pipeline(config: str):
    from src.retrieval.pipeline import RetrievalPipeline
    return RetrievalPipeline(config=config)


@st.cache_resource
def get_rag_generator(config: str, n_context_chunks: int):
    from src.generation import RAGGenerator
    return RAGGenerator(config=config, n_context_chunks=n_context_chunks)


def get_chroma_count() -> int:
    try:
        return get_chroma_store().count()
    except Exception:
        return 0


def get_indexed_papers_count() -> int:
    try:
        return len(get_chroma_store().list_indexed_arxiv_ids())
    except Exception:
        return 0


# ---- Barre latérale ----
with st.sidebar:
    st.title("ArXiv RAG")
    st.caption("Posez des questions à vos articles arXiv, avec les sources sous les yeux.")

    st.divider()
    st.subheader("État de l'index")

    chroma_count = get_chroma_count()
    papers_count = get_indexed_papers_count()
    col_a, col_b = st.columns(2)
    col_a.metric("Articles", papers_count)
    col_b.metric("Passages", chroma_count)

    st.divider()
    st.subheader("Filtre")
    domain = st.selectbox(
        "Domaine",
        ["(tous)"] + list(ARXIV_DOMAINS.keys()),
        format_func=lambda d: d if d == "(tous)" else DOMAIN_LABELS.get(d, d),
        help="Limite les réponses aux articles d'un domaine précis.",
    )
    domain_filter = None if domain == "(tous)" else domain

    st.divider()
    st.subheader("Pile technique")
    st.caption(f"Embedding : `{settings.embedding_model}`")
    st.caption(f"Reranker  : `{settings.reranker_model}`")
    st.caption(f"LLM       : `{settings.mistral_model}`")
    api_ok = bool(settings.mistral_api_key)
    st.caption(f"Clé Mistral : {'configurée' if api_ok else 'manquante'}")


tab_chat, tab_ingest, tab_eval = st.tabs(["Chat", "Ingestion", "Évaluation"])


# ---- Onglet 1 : Chat ----
with tab_chat:
    st.header("Poser une question")

    if chroma_count == 0:
        st.warning(
            "ChromaDB est vide. Ajoutez d'abord des articles depuis l'onglet Ingestion."
        )
    elif not api_ok:
        st.warning(
            "La clé Mistral n'est pas configurée. La génération est désactivée, "
            "mais vous pouvez quand même tester la recherche de sources."
        )

    col_cfg, col_topk = st.columns([3, 1])
    with col_cfg:
        config = st.radio(
            "Stratégie de recherche",
            ["hybrid_rerank", "hybrid", "semantic", "bm25"],
            format_func=lambda c: STRATEGY_LABELS.get(c, c),
            horizontal=True,
            help=(
                "Hybride + reranking donne les réponses les plus fiables. "
                "Les modes plus simples sont surtout utiles pour comparer."
            ),
        )
    with col_topk:
        top_k = st.slider("Sources", 1, 10, 5)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for entry in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            ans = entry["answer"]
            if ans.no_answer:
                st.warning(ans.answer)
            else:
                st.markdown(ans.answer_with_links)

            cols = st.columns(4)
            cols[0].caption(f"{ans.latency_ms:.0f} ms")
            cols[1].caption(f"config : {ans.config}")
            cols[2].caption(f"{len(ans.citations)} citations")
            cols[3].caption(
                f"{len(ans.used_citation_numbers)} utilisées"
                if ans.used_citation_numbers else "-"
            )

            if ans.citations:
                with st.expander(f"Sources ({len(ans.citations)})"):
                    for c in ans.citations:
                        used = c.number in ans.used_citation_numbers
                        prefix = "[utilisée]" if used else "[non utilisée]"
                        st.markdown(
                            f"`{prefix}` **[{c.number}]** {c.paper_title} "
                            f"- *{c.section}*"
                        )
                        st.caption(f"{c.short_authors} - [arXiv]({c.abs_url})")
                        st.text(c.text[:400] + ("..." if len(c.text) > 400 else ""))
                        st.divider()

    question = st.chat_input("Ex. : Quelle est l'architecture du Vision Transformer ?")
    if question:
        st.session_state.chat_history.append({"question": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Je cherche dans les articles, puis je rédige la réponse..."):
                try:
                    if api_ok:
                        gen = get_rag_generator(config, top_k)
                        ans = gen.answer(question, domain=domain_filter)
                    else:
                        # Repli en mode recherche seule quand aucune clé API n'est configurée.
                        from src.generation.models import Citation, RAGAnswer
                        pipeline = get_retrieval_pipeline(config)
                        results = pipeline.retrieve(
                            question, top_k=top_k, domain=domain_filter,
                        )
                        cits = [
                            Citation.from_retrieval_result(i + 1, r)
                            for i, r in enumerate(results)
                        ]
                        ans = RAGAnswer(
                            question=question,
                            answer="La génération est désactivée. Les sources retrouvées sont listées ci-dessous.",
                            answer_with_links="La génération est désactivée. Les sources retrouvées sont listées ci-dessous.",
                            citations=cits,
                            used_citation_numbers=[],
                            config=config,
                            domain=domain_filter,
                            no_answer=True,
                        )
                except Exception as e:
                    st.error(f"Erreur : {e}")
                    ans = None

            if ans is not None:
                st.session_state.chat_history[-1] = {
                    "question": question, "answer": ans,
                }
                st.rerun()

    if st.session_state.chat_history:
        if st.button("Effacer l'historique"):
            st.session_state.chat_history = []
            st.rerun()


# ---- Onglet 2 : Ingestion ----
with tab_ingest:
    st.header("Ingestion et indexation")
    st.caption(
        "Ajoutez des articles au corpus, puis préparez-les pour la recherche."
    )

    st.subheader("Étape 1 : récupérer des articles depuis arXiv")
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        ing_domain = st.selectbox(
            "Domaine arXiv",
            list(ARXIV_DOMAINS.keys()),
            format_func=lambda d: DOMAIN_LABELS.get(d, d),
            key="ing_domain",
        )
    with col2:
        n_papers = st.slider(
            "Nombre", 5, 50, settings.default_num_papers, key="ing_n",
        )
    with col3:
        st.write("")
        st.write("")
        run_ingest = st.button("Lancer l'ingestion", type="primary")

    if run_ingest:
        from src.ingestion.pipeline import ingest

        with st.status("Ingestion en cours...", expanded=True) as status:
            st.write(f"Recherche des {n_papers} derniers articles en {DOMAIN_LABELS.get(ing_domain, ing_domain)}...")
            try:
                t_start = time.perf_counter()
                new_papers = ingest(ing_domain, n_papers, force_redownload=False)
                elapsed = time.perf_counter() - t_start
                if new_papers:
                    status.update(
                        label=f"{len(new_papers)} articles ajoutés en {elapsed:.0f}s",
                        state="complete",
                    )
                    st.write(f"{len(new_papers)} nouveaux articles téléchargés.")
                    for p in new_papers[:10]:
                        st.write(f"  - [{p.arxiv_id}] {p.title[:80]}")
                    if len(new_papers) > 10:
                        st.write(f"  ... et {len(new_papers) - 10} autres")
                else:
                    status.update(
                        label="Aucun nouvel article : tout est déjà en cache",
                        state="complete",
                    )
            except Exception as e:
                status.update(label=f"Erreur : {e}", state="error")
                st.exception(e)

    st.divider()

    st.subheader("Étape 2 : préparer l'index de recherche")
    st.caption(
        "Le texte est extrait des PDF, découpé en passages, puis envoyé dans ChromaDB. "
        "Le modèle BGE est téléchargé au premier lancement (~130 Mo)."
    )

    col_idx1, col_idx2, col_idx3 = st.columns([2, 1, 1])
    with col_idx1:
        idx_domain_choice = st.selectbox(
            "Filtre de domaine (ou tous)",
            ["(tous)"] + list(ARXIV_DOMAINS.keys()),
            format_func=lambda d: d if d == "(tous)" else DOMAIN_LABELS.get(d, d),
            key="idx_domain",
        )
        idx_domain = None if idx_domain_choice == "(tous)" else idx_domain_choice
    with col_idx2:
        no_cache = st.checkbox("Relire les PDF même s'ils sont en cache", value=False, key="idx_force")
    with col_idx3:
        st.write("")
        st.write("")
        run_index = st.button("Indexer", type="primary")

    if run_index:
        from src.indexing.pipeline import run as run_indexing

        with st.status("Indexation en cours...", expanded=True) as status:
            try:
                t_start = time.perf_counter()
                run_indexing(domain=idx_domain, use_cache=not no_cache)
                elapsed = time.perf_counter() - t_start
                # Réinitialise les singletons cachés pour refléter les nouveaux passages.
                get_chroma_store.clear()
                get_retrieval_pipeline.clear()
                get_rag_generator.clear()
                status.update(
                    label=f"Indexation terminée en {elapsed:.0f}s",
                    state="complete",
                )
                st.success(
                    f"La collection contient maintenant {get_chroma_count()} passages "
                    f"({get_indexed_papers_count()} articles)"
                )
            except Exception as e:
                status.update(label=f"Erreur : {e}", state="error")
                st.exception(e)


# ---- Onglet 3 : Évaluation ----
with tab_eval:
    st.header("Évaluation RAGAS")
    st.caption(
        "Deux questions suffisent pour vérifier que tout tourne. Pour comparer les "
        "stratégies sérieusement, utilisez un échantillon plus large."
    )

    from src.evaluation.benchmark import LATEST_RESULTS_PATH
    from src.evaluation.dataset import REFERENCE_DATASET_PATH

    if REFERENCE_DATASET_PATH.exists():
        try:
            with open(REFERENCE_DATASET_PATH, "r", encoding="utf-8") as f:
                ref_data = json.load(f)
            n_questions = len(
                ref_data.get("questions", []) if isinstance(ref_data, dict) else ref_data
            )
            st.info(
                f"Jeu de données : {n_questions} questions dans `{REFERENCE_DATASET_PATH.name}`"
            )
        except Exception as e:
            st.error(f"Impossible de lire le jeu de données : {e}")
            n_questions = 0
    else:
        st.warning(
            f"Aucun jeu de référence trouvé. Créez `{REFERENCE_DATASET_PATH}` "
            f"(voir `eval/README.md`)."
        )
        n_questions = 0

    st.divider()

    st.subheader("Lancer un benchmark")
    col_e1, col_e2, col_e3 = st.columns([2, 1, 1])
    with col_e1:
        configs_to_eval = st.multiselect(
            "Configurations à évaluer",
            ["semantic", "hybrid", "hybrid_rerank"],
            format_func=lambda c: STRATEGY_LABELS.get(c, c),
            default=["hybrid_rerank"],
        )
    with col_e2:
        eval_limit = st.number_input(
            "Limite", min_value=1, max_value=100,
            value=min(2, n_questions) if n_questions else 2,
        )
    with col_e3:
        st.write("")
        st.write("")
        run_eval = st.button(
            "Lancer", type="primary",
            disabled=(n_questions == 0 or not api_ok),
        )
    run_ragas_scores = st.checkbox("Calculer les scores RAGAS", value=True)

    if not api_ok:
        st.caption("Évaluation désactivée : clé Mistral manquante.")

    if run_eval and configs_to_eval:
        from src.evaluation.benchmark import benchmark
        from src.evaluation.dataset import load_reference_dataset

        with st.status(
            f"Benchmark en cours sur {eval_limit} questions x {len(configs_to_eval)} configurations...",
            expanded=True,
        ) as status:
            try:
                qs = load_reference_dataset(limit=int(eval_limit))
                st.write(f"{len(qs)} questions chargées.")
                st.write(
                    f"Temps estimé : ~{len(qs) * len(configs_to_eval) * (35 if run_ragas_scores else 8)} s "
                    f"({'RAGAS inclus' if run_ragas_scores else 'génération seule'})"
                )
                results = benchmark(
                    configs=configs_to_eval,
                    questions=qs,
                    run_ragas=run_ragas_scores,
                )
                status.update(label="Benchmark terminé", state="complete")
            except Exception as e:
                status.update(label=f"Erreur : {e}", state="error")
                st.exception(e)

    st.divider()

    st.subheader("Derniers résultats")
    if not LATEST_RESULTS_PATH.exists():
        st.info("Aucun benchmark n'a encore été lancé.")
    else:
        try:
            with open(LATEST_RESULTS_PATH, "r", encoding="utf-8") as f:
                results = json.load(f)

            st.caption(
                f"Exécution du {results.get('timestamp', '?')} "
                f"avec {results.get('n_questions', '?')} questions"
            )

            configs = list(results["results"].keys())
            if configs:
                first_scores = results["results"][configs[0]]["scores"]
                metric_names = [
                    k for k, v in first_scores.items()
                    if isinstance(v, (int, float))
                ]

                if metric_names:
                    display_metrics = [
                        METRIC_LABELS.get(m, m)
                        for m in metric_names + ["avg_latency_ms", "no_answer_rate"]
                    ]
                    table_data = {
                        "Métrique": display_metrics
                    }
                    for cfg in configs:
                        col = []
                        for m in metric_names:
                            val = results["results"][cfg]["scores"].get(m)
                            col.append(f"{val:.4f}" if isinstance(val, (int, float)) else "-")
                        col.append(f"{results['results'][cfg]['avg_latency_ms']:.0f}")
                        col.append(
                            f"{results['results'][cfg]['no_answer_rate'] * 100:.0f}%"
                        )
                        table_data[cfg] = col
                    st.table(table_data)

                    st.subheader("Comparaison par métrique")
                    chart_data = {}
                    for m in metric_names:
                        chart_data[m] = {
                            cfg: results["results"][cfg]["scores"].get(m, 0)
                            for cfg in configs
                        }

                    n = len(metric_names)
                    for i in range(0, n, 2):
                        cols = st.columns(2)
                        for j, m in enumerate(metric_names[i:i + 2]):
                            with cols[j]:
                                st.markdown(f"**{METRIC_LABELS.get(m, m)}**")
                                st.bar_chart(chart_data[m], height=250)
                else:
                    st.warning("Aucune métrique numérique : le scoring a peut-être échoué.")

            with st.expander("Détails par question"):
                detail_cfg = st.selectbox("Configuration", configs, key="detail_cfg")
                per_q = results["results"][detail_cfg].get("per_question", [])
                for i, q in enumerate(per_q, 1):
                    st.markdown(f"**Q{i}.** {q['question']}")
                    st.caption(
                        f"latence={q['latency_ms']:.0f}ms - "
                        f"citations={q['n_citations']} - "
                        f"utilisées={q['used_citations']} - "
                        f"sans_réponse={q['no_answer']}"
                    )
                    st.text(
                        q["answer"][:300]
                        + ("..." if len(q.get("answer", "")) > 300 else "")
                    )
                    st.divider()

        except Exception as e:
            st.error(f"Impossible de lire les résultats : {e}")

    st.divider()
    st.caption(
        "Pour ajouter des questions, modifiez "
        f"`{REFERENCE_DATASET_PATH}` puis relancez le benchmark depuis l'interface ou "
        "avec `python -m src.evaluation.benchmark`."
    )


st.markdown("---")
st.caption(
    "Assistant RAG arXiv - "
    "Pile technique : ChromaDB, BGE, BM25, CrossEncoder, Mistral, RAGAS, Streamlit"
)
