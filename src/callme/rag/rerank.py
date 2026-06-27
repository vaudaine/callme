"""Re-classement (re-ranking) des candidats récupérés.

Pipeline en deux temps, standard en RAG :
  1. la recherche vectorielle ramène BEAUCOUP de candidats (rappel élevé, très
     rapide, mais comparaison de deux vecteurs calculés séparément) ;
  2. un *cross-encoder* re-classe ces candidats finement (il lit la requête ET
     le passage ENSEMBLE, donc bien plus précis), et on ne garde que le top-k.

Ce module ne contient que la logique de tri, indépendante du modèle : on lui
passe un ``scorer`` (typiquement ``CrossEncoder.predict``). C'est testable sans
charger le moindre modèle.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

# Un scorer prend des paires (requête, passage) et renvoie un score par paire.
Scorer = Callable[[list[tuple[str, str]]], Sequence[float]]


def rerank(
    scorer: Scorer, query: str, passages: Sequence[str], top_k: int
) -> list[int]:
    """Renvoie les INDICES des ``top_k`` passages les plus pertinents, reclassés.

    On renvoie des indices (et pas les passages) pour que l'appelant puisse
    réordonner ce qu'il veut en parallèle (les nœuds, leurs métadonnées, etc.).

    Args:
        scorer: fonction (paires) -> scores ; score haut = plus pertinent.
        query: la requête (ce que vient de dire l'appelant).
        passages: les textes candidats.
        top_k: nombre de passages à garder.

    Returns:
        Les indices des meilleurs passages, du plus au moins pertinent.
    """
    if not passages or top_k <= 0:
        return []
    pairs = [(query, p) for p in passages]
    scores = list(scorer(pairs))
    order = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)
    return order[:top_k]
