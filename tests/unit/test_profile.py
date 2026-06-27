"""Tests de la construction du prompt de profil appelant (logique pure)."""

from __future__ import annotations

from callme.rag.profile import build_summary_prompt


def test_prompt_inclut_fiche_precedente_et_appel() -> None:
    convo = [
        {"speaker": "caller", "text": "Je suis Paul, je viens dimanche."},
        {"speaker": "assistant", "text": "Très bien Paul, c'est noté."},
    ]
    p = build_summary_prompt("Paul, ami de la famille.", convo, "Paul")
    assert "Paul, ami de la famille." in p
    assert "Je suis Paul, je viens dimanche." in p
    assert "Très bien Paul" in p
    assert "Paul" in p


def test_prompt_sans_fiche_precedente() -> None:
    p = build_summary_prompt(None, [{"speaker": "caller", "text": "Allô"}])
    assert "aucune fiche" in p


def test_prompt_sans_contenu() -> None:
    p = build_summary_prompt("Fiche", [{"speaker": "caller", "text": "   "}])
    assert "appel sans contenu" in p


def test_prompt_demande_concision() -> None:
    p = build_summary_prompt(None, [{"speaker": "caller", "text": "Bonjour"}])
    assert "1 à 3 phrases" in p
