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


def test_prefilter_pas_assez_dappels() -> None:
    r = Reputation(phone="+33612345678")
    r.bump("demarchage")
    r.bump("demarchage")  # seulement 2 appels < min_calls=3
    assert r.prefilter_verdict() is None


def test_prefilter_demarchage_domine() -> None:
    r = Reputation(phone="+33612345678")
    for _ in range(4):
        r.bump("demarchage")
    r.bump("legitime")  # 4/5 = 80% > 75%
    assert r.prefilter_verdict() == "demarchage"


def test_prefilter_pas_de_domination() -> None:
    r = Reputation(phone="+33612345678")
    for _ in range(2):
        r.bump("demarchage")
    for _ in range(2):
        r.bump("legitime")  # 50/50 -> rien ne domine
    assert r.prefilter_verdict() is None


def test_prefilter_signalement_humain_immediat() -> None:
    # Un seul signalement humain "frauduleux" suffit, même sans historique IA
    r = Reputation(phone="+33612345678")
    r.bump("frauduleux", manual=True)
    assert r.prefilter_verdict() == "frauduleux"


def test_should_block_desactive_par_defaut() -> None:
    r = Reputation(phone="+33612345678")
    r.bump("frauduleux", manual=True)  # verdict = frauduleux
    assert r.should_block(auto_filter=False) is False  # toggle off -> jamais


def test_should_block_actif_et_mauvaise_reputation() -> None:
    r = Reputation(phone="+33612345678")
    r.bump("frauduleux", manual=True)
    assert r.should_block(auto_filter=True) is True


def test_should_block_actif_mais_reputation_ok() -> None:
    r = Reputation(phone="+33612345678")
    for _ in range(5):
        r.bump("legitime")
    assert r.should_block(auto_filter=True) is False


def test_structural_verdict_si_pas_dhistorique() -> None:
    r = Reputation(phone="+33162345678")
    assert r.prefilter_verdict(structural_verdict="demarchage") == "demarchage"


def test_structural_verdict_ignore_si_aucun_signal() -> None:
    r = Reputation(phone="+33612345678")
    assert r.prefilter_verdict(structural_verdict=None) is None


def test_structural_verdict_efface_par_historique_suffisant() -> None:
    r = Reputation(phone="+33162345678")
    for _ in range(2):
        r.bump("demarchage")
    for _ in range(2):
        r.bump("legitime")  # 50/50, pas de domination, total_auto=4 >= 3
    assert r.prefilter_verdict(structural_verdict="demarchage") is None


def test_structural_verdict_efface_par_classement_humain() -> None:
    r = Reputation(phone="+33162345678")
    r.bump("legitime", manual=True)  # un humain dit "légitime"
    assert r.prefilter_verdict(structural_verdict="demarchage") is None


def test_should_block_avec_structural_verdict() -> None:
    r = Reputation(phone="+33162345678")
    assert r.should_block(auto_filter=True, structural_verdict="demarchage") is True
    assert r.should_block(auto_filter=False, structural_verdict="demarchage") is False
