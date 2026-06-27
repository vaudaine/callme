"""Harnais d'évaluation : applique un prédicteur/récupérateur à un jeu de cas.

Le harnais ne sait PAS comment prédire : on lui passe une fonction. Cela le rend
testable avec des faux, et utilisable en vrai (le runner branche le pipeline IA
ou la mémoire RAG). C'est l'inversion de dépendance habituelle.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from callme.eval import metrics

# Un prédicteur de classification : transcription -> type d'appel (str).
ClassifyFn = Callable[[str], str]
# Un récupérateur : requête -> liste d'identifiants de souvenirs (ordonnée).
RetrieveFn = Callable[[str], Sequence[str]]


def evaluate_classification(
    classify: ClassifyFn,
    cases: Sequence[dict],
    labels: Sequence[str],
) -> dict:
    """Évalue la classification sur des cas ``{transcript, expected_type}``.

    Renvoie exactitude, métriques par classe et matrice de confusion.
    """
    gold = [c["expected_type"] for c in cases]
    pred = [classify(c["transcript"]) for c in cases]
    return {
        "n": len(cases),
        "accuracy": metrics.accuracy(gold, pred),
        "per_class": metrics.precision_recall_f1(gold, pred, labels),
        "confusion": metrics.confusion_matrix(gold, pred, labels),
        "predictions": list(zip(gold, pred, strict=True)),
    }


def evaluate_retrieval(
    retrieve: RetrieveFn,
    cases: Sequence[dict],
    k: int = 3,
) -> dict:
    """Évalue la récupération sur des cas ``{query, relevant_ids}``.

    Renvoie recall@k, precision@k et MRR moyens.
    """
    relevants = [c["relevant_ids"] for c in cases]
    retrieveds = [list(retrieve(c["query"])) for c in cases]

    recalls = [
        metrics.recall_at_k(rel, ret, k)
        for rel, ret in zip(relevants, retrieveds, strict=True)
    ]
    precisions = [
        metrics.precision_at_k(rel, ret, k)
        for rel, ret in zip(relevants, retrieveds, strict=True)
    ]
    return {
        "n": len(cases),
        "k": k,
        "recall_at_k": sum(recalls) / len(recalls) if recalls else 0.0,
        "precision_at_k": sum(precisions) / len(precisions) if precisions else 0.0,
        "mrr": metrics.mean_reciprocal_rank(relevants, retrieveds),
    }
