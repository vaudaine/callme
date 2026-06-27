"""Métriques d'évaluation (pures, sans I/O, testables).

Deux familles :
  - **classification** : précision/rappel/F1 par classe + exactitude globale et
    matrice de confusion (pour la classification démarchage/fraude/légitime) ;
  - **récupération** : recall@k, precision@k, MRR (pour juger si le bon souvenir
    remonte bien dans le RAG).
"""

from __future__ import annotations

from collections.abc import Sequence


# ----------------------------------------------------------------------------
#  Classification
# ----------------------------------------------------------------------------
def accuracy(gold: Sequence[str], pred: Sequence[str]) -> float:
    """Proportion de prédictions exactes."""
    if not gold:
        return 0.0
    correct = sum(g == p for g, p in zip(gold, pred, strict=True))
    return correct / len(gold)


def confusion_matrix(
    gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]
) -> dict[str, dict[str, int]]:
    """Matrice de confusion : matrix[vrai][prédit] = nombre d'occurrences."""
    matrix = {a: dict.fromkeys(labels, 0) for a in labels}
    for g, p in zip(gold, pred, strict=True):
        if g in matrix and p in matrix[g]:
            matrix[g][p] += 1
    return matrix


def precision_recall_f1(
    gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]
) -> dict[str, dict[str, float]]:
    """Précision/rappel/F1 par classe (clé ``macro`` pour la moyenne)."""
    out: dict[str, dict[str, float]] = {}
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, pred, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, pred, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, pred, strict=True))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        out[label] = {"precision": precision, "recall": recall, "f1": f1}

    n = len(labels)
    out["macro"] = {
        "precision": sum(out[x]["precision"] for x in labels) / n if n else 0.0,
        "recall": sum(out[x]["recall"] for x in labels) / n if n else 0.0,
        "f1": sum(out[x]["f1"] for x in labels) / n if n else 0.0,
    }
    return out


# ----------------------------------------------------------------------------
#  Récupération (RAG)
# ----------------------------------------------------------------------------
def recall_at_k(relevant: Sequence[str], retrieved: Sequence[str], k: int) -> float:
    """Part des éléments pertinents présents dans les k premiers récupérés."""
    if not relevant:
        return 0.0
    top = set(retrieved[:k])
    hits = sum(1 for r in relevant if r in top)
    return hits / len(relevant)


def precision_at_k(relevant: Sequence[str], retrieved: Sequence[str], k: int) -> float:
    """Part des k premiers récupérés qui sont pertinents."""
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    if not top:
        return 0.0
    rel = set(relevant)
    hits = sum(1 for r in top if r in rel)
    return hits / len(top)


def reciprocal_rank(relevant: Sequence[str], retrieved: Sequence[str]) -> float:
    """1 / rang du premier élément pertinent (0 si aucun)."""
    rel = set(relevant)
    for i, r in enumerate(retrieved, start=1):
        if r in rel:
            return 1.0 / i
    return 0.0


def mean_reciprocal_rank(
    relevants: Sequence[Sequence[str]], retrieveds: Sequence[Sequence[str]]
) -> float:
    """MRR sur un ensemble de requêtes."""
    if not relevants:
        return 0.0
    total = sum(
        reciprocal_rank(rel, ret)
        for rel, ret in zip(relevants, retrieveds, strict=True)
    )
    return total / len(relevants)
