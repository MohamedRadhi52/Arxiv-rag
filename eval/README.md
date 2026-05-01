# Évaluation du système RAG

Ce dossier contient le jeu de questions utilisé pour évaluer les configurations
de recherche et les sorties locales des benchmarks.

## Contenu

```text
eval/
  reference_qa.json       jeu de questions de référence
  results/.gitkeep        dossier de sorties locales ignorées par Git
  README.md               ce document
```

Le fichier `reference_qa.json` contient 50 questions en français. Chaque question
est associée à une réponse attendue, à un ou plusieurs identifiants arXiv et à un
domaine de recherche.

## Format du jeu de référence

```json
{
  "questions": [
    {
      "question": "Quel problème traite ArtiAD ?",
      "ground_truth": "ArtiAD évalue la détection d'anomalies 3D sur des objets articulés...",
      "ground_truth_arxiv_ids": ["2604.26868v1"],
      "domain": "Computer Vision",
      "difficulty": "medium"
    }
  ]
}
```

| Champ | Obligatoire | Rôle |
|---|---|---|
| `question` | oui | Question envoyée au système RAG |
| `ground_truth` | oui | Réponse attendue utilisée par RAGAS |
| `ground_truth_arxiv_ids` | non | Articles censés contenir la réponse |
| `domain` | non | Filtre transmis au retriever |
| `difficulty` | non | Niveau indicatif: `easy`, `medium` ou `hard` |

## Lancer une évaluation

Test rapide: 2 questions, une seule configuration.

```bash
python -m src.evaluation.benchmark
```

Génération seule, sans scoring RAGAS.

```bash
python -m src.evaluation.benchmark --skip-ragas
```

Comparaison complète sur les 50 questions du fichier.

```bash
python -m src.evaluation.benchmark --configs semantic hybrid hybrid_rerank --limit 50
```

Jeu de données personnalisé.

```bash
python -m src.evaluation.benchmark --dataset eval/my_qa.json --limit 10
```

Les résultats sont sauvegardés dans un dossier local
`eval/results/run_<timestamp>/results.json`. Le fichier
`eval/results/latest.json` pointe vers le dernier run pour l'interface Streamlit.
Ces fichiers sont ignorés par Git.

## Métriques

| Métrique | Ce qu'elle mesure | Plage |
|---|---|---|
| `faithfulness` | La réponse reste-t-elle fondée sur les sources fournies ? | [0, 1] |
| `answer_relevancy` | La réponse traite-t-elle vraiment la question ? | [0, 1] |
| `context_precision` | Les passages retrouvés sont-ils utiles ? | [0, 1] |
| `context_recall` | Le retriever retrouve-t-il assez de contexte utile ? | [0, 1] |
| `avg_latency_ms` | Temps moyen de génération par question | millisecondes |
| `no_answer_rate` | Part des questions refusées faute de contexte suffisant | [0, 1] |

## Dernier résultat local

Dernière exécution lue dans `eval/results/latest.json`:
`2026-04-30T08:09:30Z`, 50 questions, configurations `hybrid_rerank`,
`semantic` et `hybrid`.

| Métrique | hybrid_rerank | semantic | hybrid |
|---|---:|---:|---:|
| Fidélité aux sources | 0.8350 | 0.8050 | 0.7077 |
| Pertinence de la réponse | 0.7220 | 0.7078 | 0.6630 |
| Précision du contexte | 0.9471 | 0.9212 | 0.8510 |
| Rappel du contexte | 0.9217 | 0.7367 | 0.8230 |
| Latence moyenne | 4 648 ms | 2 718 ms | 3 647 ms |
| Taux sans réponse | 14 % | 16 % | 22 % |

Lecture rapide:

- `hybrid_rerank` donne les meilleurs scores de qualité et le plus faible taux
  de refus.
- `semantic` est plus rapide, mais perd surtout en rappel du contexte.
- `hybrid` seul améliore le rappel par rapport au sémantique, mais ses scores de
  réponse et de précision restent plus faibles que la version rerankée.

## Coût et temps d'exécution

RAGAS utilise Mistral comme juge et peut donc prendre du temps sur 50 questions.
Pendant le développement, garder le mode rapide par défaut suffit pour vérifier
que la génération, les citations et le scoring fonctionnent. La comparaison sur
50 questions est à réserver aux runs de validation.
