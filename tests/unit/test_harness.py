"""Tests du harnais d'évaluation (avec prédicteurs/récupérateurs factices)."""

from __future__ import annotations

from callme.eval.harness import evaluate_classification, evaluate_retrieval

LABELS = ["demarchage", "frauduleux", "legitime"]


def test_evaluate_classification_parfait() -> None:
    cases = [
        {"transcript": "pub", "expected_type": "demarchage"},
        {"transcript": "arnaque", "expected_type": "frauduleux"},
    ]
    table = {"pub": "demarchage", "arnaque": "frauduleux"}
    res = evaluate_classification(lambda t: table[t], cases, LABELS)
    assert res["accuracy"] == 1.0
    assert res["n"] == 2


def test_evaluate_classification_avec_erreur() -> None:
    cases = [
        {"transcript": "pub", "expected_type": "demarchage"},
        {"transcript": "ami", "expected_type": "legitime"},
    ]
    # Tout classé "demarchage" -> 1 bon sur 2
    res = evaluate_classification(lambda t: "demarchage", cases, LABELS)
    assert res["accuracy"] == 0.5


def test_evaluate_retrieval() -> None:
    cases = [
        {"query": "vin", "relevant_ids": ["m_vin"]},
        {"query": "heure", "relevant_ids": ["m_heure"]},
    ]
    table = {"vin": ["m_vin", "m_x"], "heure": ["m_y", "m_heure"]}
    res = evaluate_retrieval(lambda q: table[q], cases, k=3)
    assert res["recall_at_k"] == 1.0
    assert res["mrr"] == 0.75  # rangs 1 et 2
