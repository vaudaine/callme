"""Tests des outils de l'agent et de la logique de décision (purs)."""

from __future__ import annotations

from callme.agent.tools import CallSession, dispatch


def test_classifier_fraude_raccroche() -> None:
    s = CallSession()
    res = dispatch(s, "classifier", {"call_type": "frauduleux", "raison": "demande CB"})
    assert s.is_decided() is True
    assert s.should_hangup is True
    assert s.call_type == "frauduleux"
    assert "frauduleux" in res.content


def test_classifier_demarchage_raccroche() -> None:
    s = CallSession()
    dispatch(s, "classifier", {"call_type": "demarchage"})
    assert s.should_hangup is True
    assert s.is_decided() is True


def test_classifier_legitime_continue_sans_raccrocher() -> None:
    s = CallSession()
    dispatch(s, "classifier", {"call_type": "legitime"})
    assert s.is_decided() is True
    assert s.should_hangup is False


def test_classifier_inconnu_ne_decide_pas() -> None:
    s = CallSession()
    dispatch(s, "classifier", {"call_type": "inconnu"})
    assert s.is_decided() is False
    assert s.should_hangup is False


def test_classifier_type_invalide_devient_inconnu() -> None:
    s = CallSession()
    dispatch(s, "classifier", {"call_type": "n'importe quoi"})
    assert s.call_type == "inconnu"
    assert s.is_decided() is False


def test_raccrocher() -> None:
    s = CallSession()
    dispatch(s, "raccrocher", {"raison": "spam"})
    assert s.should_hangup is True
    assert s.is_decided() is True


def test_chercher_souvenir_avec_memoire() -> None:
    s = CallSession(memory_search=lambda q: ["Paul amène du vin", "RDV à midi"])
    res = dispatch(s, "chercher_souvenir", {"requete": "que ramène Paul"})
    assert "vin" in res.content


def test_chercher_souvenir_sans_memoire() -> None:
    s = CallSession(memory_search=None)
    res = dispatch(s, "chercher_souvenir", {"requete": "x"})
    assert "aucune mémoire" in res.content


def test_chercher_souvenir_vide() -> None:
    s = CallSession(memory_search=lambda q: [])
    res = dispatch(s, "chercher_souvenir", {"requete": "x"})
    assert "aucun souvenir" in res.content


def test_prendre_message() -> None:
    s = CallSession()
    res = dispatch(s, "prendre_message", {"texte": "Rappeler Paul demain"})
    assert s.message == "Rappeler Paul demain"
    assert res.spoken  # dit quelque chose à voix haute


def test_demander_precision_parle() -> None:
    s = CallSession()
    res = dispatch(s, "demander_precision", {"question": "C'est à quel sujet ?"})
    assert res.spoken == "C'est à quel sujet ?"
    assert s.is_decided() is False


def test_dispatch_outil_inconnu() -> None:
    s = CallSession()
    res = dispatch(s, "outil_bidon", {})
    assert "inconnu" in res.content


def test_dispatch_arguments_invalides() -> None:
    s = CallSession()
    # 'requete' manquant pour chercher_souvenir
    res = dispatch(s, "chercher_souvenir", {"mauvais_arg": "x"})
    assert "invalides" in res.content


def test_trace_accumule_les_outils() -> None:
    s = CallSession(memory_search=lambda q: ["x"])
    dispatch(s, "chercher_souvenir", {"requete": "a"})
    dispatch(s, "classifier", {"call_type": "legitime"})
    assert s.trace == ["chercher_souvenir", "classifier:legitime"]


# --- Pont serveur <-> agent : drive_decision ---
from callme.agent.tools import drive_decision  # noqa: E402


def test_drive_decision_fraude_raccroche_meme_sans_signal() -> None:
    # Type frauduleux -> raccrochage même si le LLM n'a pas signalé la fin
    s = CallSession()
    hangup = drive_decision(s, "frauduleux", end_call=False, objet="demande CB")
    assert hangup is True
    assert s.is_decided() is True


def test_drive_decision_demarchage_raccroche() -> None:
    s = CallSession()
    assert drive_decision(s, "demarchage", end_call=False) is True


def test_drive_decision_legitime_continue() -> None:
    # Légitime sans signal de fin -> on ne raccroche pas
    s = CallSession()
    assert drive_decision(s, "legitime", end_call=False) is False
    assert s.is_decided() is True


def test_drive_decision_legitime_avec_signal_de_fin() -> None:
    # Légitime + "au revoir" détecté -> raccrochage de fin d'appel
    s = CallSession()
    assert drive_decision(s, "legitime", end_call=True) is True


def test_drive_decision_inconnu_ne_raccroche_pas() -> None:
    s = CallSession()
    assert drive_decision(s, "inconnu", end_call=False) is False
    assert s.is_decided() is False


def test_proposer_rendez_vous() -> None:
    s = CallSession()
    res = dispatch(s, "proposer_rendez_vous", {"details": "mardi 14h, consultation"})
    assert s.rendezvous == "mardi 14h, consultation"
    assert "rendez-vous" in res.spoken.lower()
    assert "proposer_rendez_vous" in s.trace
