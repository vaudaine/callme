"""Tests des métriques d'évaluation (pures)."""

from __future__ import annotations

from callme.eval import metrics

LABELS = ["demarchage", "frauduleux", "legitime"]


def test_accuracy() -> None:
    gold = ["legitime", "demarchage", "frauduleux"]
    pred = ["legitime", "demarchage", "legitime"]
    assert metrics.accuracy(gold, pred) == 2 / 3


def test_accuracy_vide() -> None:
    assert metrics.accuracy([], []) == 0.0


def test_confusion_matrix() -> None:
    gold = ["legitime", "demarchage"]
    pred = ["legitime", "legitime"]
    m = metrics.confusion_matrix(gold, pred, LABELS)
    assert m["legitime"]["legitime"] == 1
    assert m["demarchage"]["legitime"] == 1
    assert m["demarchage"]["demarchage"] == 0


def test_precision_recall_f1_parfait() -> None:
    gold = ["demarchage", "frauduleux", "legitime"]
    pred = ["demarchage", "frauduleux", "legitime"]
    prf = metrics.precision_recall_f1(gold, pred, LABELS)
    assert prf["macro"]["f1"] == 1.0
    assert prf["legitime"]["precision"] == 1.0


def test_recall_at_k() -> None:
    assert metrics.recall_at_k(["a"], ["b", "a", "c"], k=2) == 1.0
    assert metrics.recall_at_k(["a"], ["b", "c", "a"], k=2) == 0.0


def test_precision_at_k() -> None:
    assert metrics.precision_at_k(["a", "b"], ["a", "x"], k=2) == 0.5


def test_reciprocal_rank() -> None:
    assert metrics.reciprocal_rank(["a"], ["x", "a", "b"]) == 0.5
    assert metrics.reciprocal_rank(["a"], ["x", "y"]) == 0.0


def test_mrr() -> None:
    rels = [["a"], ["b"]]
    rets = [["a", "x"], ["x", "b"]]  # rangs 1 et 2 -> (1 + 0.5)/2
    assert metrics.mean_reciprocal_rank(rels, rets) == 0.75
