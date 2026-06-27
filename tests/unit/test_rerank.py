"""Tests du re-classement (logique de tri, avec un scorer factice)."""

from __future__ import annotations

from callme.rag.rerank import rerank


def _fake_scorer(scores_by_text: dict[str, float]):
    def scorer(pairs):
        return [scores_by_text[passage] for _query, passage in pairs]

    return scorer


def test_rerank_orders_by_score() -> None:
    passages = ["a", "b", "c"]
    scorer = _fake_scorer({"a": 0.5, "b": 0.1, "c": 0.9})
    # c (0.9) puis a (0.5)
    assert rerank(scorer, "q", passages, top_k=2) == [2, 0]


def test_rerank_top_k_caps() -> None:
    passages = ["a", "b", "c"]
    scorer = _fake_scorer({"a": 0.5, "b": 0.1, "c": 0.9})
    assert rerank(scorer, "q", passages, top_k=1) == [2]


def test_rerank_empty_passages() -> None:
    assert rerank(lambda pairs: [], "q", [], top_k=3) == []


def test_rerank_top_k_zero() -> None:
    assert rerank(lambda pairs: [1.0], "q", ["a"], top_k=0) == []


def test_rerank_keeps_all_when_top_k_large() -> None:
    passages = ["a", "b"]
    scorer = _fake_scorer({"a": 0.2, "b": 0.8})
    assert rerank(scorer, "q", passages, top_k=10) == [1, 0]
