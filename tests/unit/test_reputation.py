"""Tests de la logique de réputation des numéros (pure)."""

from __future__ import annotations

import pytest

from callme.rag.reputation import Reputation


def test_bump_auto_et_total() -> None:
    r = Reputation(phone="+33612345678")
    r.bump("demarchage")
    r.bump("demarchage")
    r.bump("frauduleux")
    assert r.auto["demarchage"] == 2
    assert r.auto["frauduleux"] == 1
    assert r.total_auto() == 3
    assert r.total_manual() == 0


def test_bump_manuel_separe_de_auto() -> None:
    r = Reputation(phone="+33612345678")
    r.bump("legitime")  # auto
    r.bump("frauduleux", manual=True)  # humain
    assert r.auto["legitime"] == 1
    assert r.manual["frauduleux"] == 1
    assert r.total_auto() == 1
    assert r.total_manual() == 1


def test_classe_invalide_devient_inconnu() -> None:
    r = Reputation(phone="+33612345678")
    r.bump("n'importe quoi")
    assert r.auto["inconnu"] == 1


def test_pourcentages_auto() -> None:
    r = Reputation(phone="+33612345678")
    r.bump("demarchage")
    r.bump("demarchage")
    r.bump("legitime")
    pct = r.percentages()
    assert pct["demarchage"] == pytest.approx(2 / 3 * 100)
    assert pct["legitime"] == pytest.approx(1 / 3 * 100)


def test_humain_fait_autorite() -> None:
    # 3 classements IA "legitime", 1 humain "frauduleux"
    r = Reputation(phone="+33612345678")
    for _ in range(3):
        r.bump("legitime")
    r.bump("frauduleux", manual=True)
    # prefer_manual : on se base sur l'humain -> 100% frauduleux
    pct = r.percentages(prefer_manual=True)
    assert pct["frauduleux"] == 100.0
    assert r.dominant(prefer_manual=True) == "frauduleux"
    # sans préférence humaine -> on retombe sur l'IA
    assert r.dominant(prefer_manual=False) == "legitime"


def test_aucune_donnee() -> None:
    r = Reputation(phone="+33612345678")
    assert r.percentages() == {}
    assert r.dominant() is None
