# Assistant RAG arXiv

Assistant de recherche pour interroger un corpus d'articles arXiv récents en IA.
Le projet récupère des articles, télécharge les PDF, extrait leur texte, construit
un index hybride, puis génère des réponses sourcées avec des liens vers arXiv.

L'objectif est de pouvoir poser une question au corpus sans perdre la trace des
sources utilisées.

## Fonctionnalités

- Recherche d'articles récents avec l'API arXiv.
- Téléchargement et cache local des PDF.
- Extraction du texte avec `pdfplumber`.
- Détection simple des sections scientifiques.
- Découpage en passages avec `RecursiveCharacterTextSplitter`.
- Indexation vectorielle persistante dans ChromaDB.
- Recherche sémantique avec embeddings BGE.
- Recherche lexicale avec BM25.
- Fusion hybride avec Reciprocal Rank Fusion.
- Reranking optionnel avec un CrossEncoder.
- Génération de réponses avec Mistral et citations obligatoires.
- Interface Streamlit en français pour l'ingestion, le chat et l'évaluation.
- Benchmark RAGAS sur un jeu de questions de référence.

## Architecture

Le pipeline est organisé en quatre étapes principales.

```text
arXiv
  -> ingestion des métadonnées et PDF
  -> parsing, sections et chunks
  -> index ChromaDB + BM25
  -> retrieval, reranking, génération et citations
```

Les modules suivent cette séparation.

```text
src/
  ingestion/     recherche arXiv, téléchargement PDF, métadonnées
  indexing/      extraction PDF, sections, chunks, embeddings, ChromaDB
  retrieval/     BM25, recherche sémantique, fusion, reranking
  generation/    prompts, client Mistral, réponses avec citations
  evaluation/    dataset de référence, RAGAS, benchmark
```

## Installation

Créer un environnement virtuel puis installer les dépendances.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Créer la configuration locale.

```bash
cp .env.example .env
```

Renseigner ensuite `MISTRAL_API_KEY` dans `.env`.

Vérifier que la configuration se charge.

```bash
python -m src.config
```

## Lancement

Démarrer l'interface Streamlit.

```bash
streamlit run app.py
```

Depuis l'interface:

1. ouvrir l'onglet `Ingestion`;
2. choisir un domaine arXiv et récupérer des articles;
3. lancer l'indexation;
4. poser des questions dans l'onglet `Chat`;
5. consulter ou lancer un benchmark dans l'onglet `Évaluation`.

## Commandes utiles

Ingestion d'articles.

```bash
python -m src.ingestion.pipeline --domain "Computer Vision" --num 10
python -m src.ingestion.pipeline --domain "Natural Language Processing" --num 5
```

Indexation.

```bash
python -m src.indexing.pipeline
python -m src.indexing.pipeline --domain "Computer Vision"
python -m src.indexing.pipeline --reset
```

Recherche depuis Python.

```python
from src.retrieval import RetrievalPipeline

pipeline = RetrievalPipeline(config="hybrid_rerank")
results = pipeline.retrieve(
    "small object detection with transformer attention",
    top_k=5,
    domain="Computer Vision",
)

for result in results:
    print(result.paper_title, result.section, result.score)
```

Génération depuis Python.

```python
from src.generation import RAGGenerator

generator = RAGGenerator(config="hybrid_rerank")
answer = generator.answer(
    "Quel est le principe de ViCrop-Det ?",
    domain="Computer Vision",
)

print(answer.answer_with_links)
```

## Évaluation

Le jeu de référence livré dans `eval/reference_qa.json` contient 50 questions.
Par défaut, le benchmark utilise seulement 2 questions et la configuration
`hybrid_rerank`, afin de vérifier rapidement que la chaîne fonctionne.

Test rapide.

```bash
python -m src.evaluation.benchmark
```

Génération seule, sans scoring RAGAS.

```bash
python -m src.evaluation.benchmark --skip-ragas
```

Comparaison complète sur les 50 questions.

```bash
python -m src.evaluation.benchmark --configs semantic hybrid hybrid_rerank --limit 50
```

Dernier benchmark local disponible: exécution du `2026-04-30T08:09:30Z` sur
50 questions.

| Métrique | hybrid_rerank | semantic | hybrid |
|---|---:|---:|---:|
| Fidélité aux sources | 0.8350 | 0.8050 | 0.7077 |
| Pertinence de la réponse | 0.7220 | 0.7078 | 0.6630 |
| Précision du contexte | 0.9471 | 0.9212 | 0.8510 |
| Rappel du contexte | 0.9217 | 0.7367 | 0.8230 |
| Latence moyenne | 4 648 ms | 2 718 ms | 3 647 ms |
| Taux sans réponse | 14 % | 16 % | 22 % |

![Derniers résultats RAGAS](resultats.png)

Sur ce run, `hybrid_rerank` est le meilleur compromis qualité: il obtient les
meilleurs scores de fidélité, de précision du contexte et de rappel, au prix
d'une latence plus élevée que la recherche sémantique seule.

Les fichiers complets de benchmark sont écrits dans `eval/results/`. Ce dossier
est ignoré par Git, car il contient des sorties locales reproductibles.

## Tests

La commande suivante évite les appels réseau et les téléchargements de modèles.

```bash
SKIP_HF_DOWNLOAD=1 venv/bin/pytest tests/ -q
```

Résultat vérifié localement:

```text
126 passed, 2 skipped
```

## Données locales

Ces éléments ne doivent pas être versionnés:

- `.env`, qui contient la clé Mistral;
- `venv/`, l'environnement virtuel local;
- `data/raw_pdfs/`, les PDF téléchargés;
- `data/parsed_text/`, le texte extrait des PDF;
- `data/chroma_db/`, la base vectorielle ChromaDB;
- `data/metadata.json`, les métadonnées d'ingestion;
- `eval/results/`, les sorties de benchmark.

Les dossiers de cache contiennent des fichiers `.gitkeep` pour conserver la
structure attendue dans le dépôt.

## Structure du dépôt

```text
arxiv-rag/
  app.py                  interface Streamlit
  requirements.txt        dépendances Python
  resultats.png           capture du dernier tableau de résultats
  src/                    code applicatif
  tests/                  tests unitaires
  eval/
    reference_qa.json     questions de référence
    README.md             documentation d'évaluation
    results/.gitkeep      dossier de sorties locales
  data/
    raw_pdfs/.gitkeep
    parsed_text/.gitkeep
    chroma_db/.gitkeep
```

## Licence

MIT
