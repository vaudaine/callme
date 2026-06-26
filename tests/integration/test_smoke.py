"""Tests d'intégration légers : le package s'importe et se câble correctement."""

from __future__ import annotations

import callme


def test_version_exposee() -> None:
    assert callme.__version__


def test_chaine_classification_bout_en_bout() -> None:
    from callme.classification import parse_llm_response

    raw = (
        "Très bien, je vous le passe.\n###\n"
        "TYPE: legitime\nINTERLOCUTEUR: Marie\nOBJET: rendez-vous\nACTION: continuer"
    )
    r = parse_llm_response(raw)
    assert r.spoken
    assert not r.should_hangup
    assert r.call_type.value == "legitime"
