# Reciprocal Rank Fusion (Cormack, Clarke, Buettcher 2009).
#
# RRF combine plusieurs classements sans calibrer leurs scores, car la similarité
# cosinus et BM25 n'ont pas la même échelle. La constante k=60 est la valeur
# utilisée dans l'article d'origine et dans beaucoup d'implémentations.
from __future__ import annotations

DEFAULT_K = 60


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = DEFAULT_K,
) -> list[tuple[str, float]]:
    # Fusionne plusieurs listes d'identifiants ordonnées avec RRF.
    #
    #     Paramètres:
    #         rankings: liste de classements ; chaque classement contient des
    #             identifiants triés du meilleur au moins bon.
    #         k: constante RRF. Plus k est grand, moins les premiers rangs dominent.
    #
    #     Retour:
    #         Liste de tuples (id, score), triée par score décroissant. Tout
    #         identifiant présent dans au moins un classement est conservé.
    #
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    # Tri secondaire stable sur l'id pour rendre les tests reproductibles.
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))
