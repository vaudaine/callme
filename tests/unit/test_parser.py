"""Tests unitaires du parsing de la reponse du LLM."""

from __future__ import annotations

from callme.classification.parser import parse_llm_response


def test_demarchage_complet() -> None:
    raw = (
        "Merci de votre appel, mais nous ne sommes pas interesses. Bonne journee.\n"
        "###\n"
        "TYPE: demarchage\n"
        "INTERLOCUTEUR: vendeur de fenetres\n"
        "OBJET: demarchage renovation\n"
        "ACTION: raccrocher\n"
    )
    parsed = parse_llm_response(raw)
    assert parsed.spoken.startswith("Merci de votre appel")
    assert parsed.type == "demarchage"
    assert parsed.interlocuteur == "vendeur de fenetres"
    assert parsed.objet == "demarchage renovation"
    assert parsed.action == "raccrocher"
    assert parsed.should_hang_up is True


def test_fraude_phrase_parlee_vide() -> None:
    raw = "\n###\nTYPE: frauduleux\nINTERLOCUTEUR: faux conseiller\nOBJET: arnaque\nACTION: raccrocher"
    parsed = parse_llm_response(raw)
    assert parsed.spoken == ""
    assert parsed.type == "frauduleux"
    assert parsed.should_hang_up is True


def test_sans_delimiteur_fallback() -> None:
    raw = "Bonjour, qui etes-vous ?"
    parsed = parse_llm_response(raw)
    assert parsed.spoken == "Bonjour, qui etes-vous ?"
    assert parsed.type == "inconnu"
    assert parsed.action == "continuer"
    assert parsed.should_hang_up is False


def test_champs_manquants_valeurs_par_defaut() -> None:
    raw = "Bonjour Paul.\n###\nTYPE: legitime\nACTION: continuer"
    parsed = parse_llm_response(raw)
    assert parsed.type == "legitime"
    assert parsed.interlocuteur == "inconnu"
    assert parsed.objet == "inconnu"


def test_valeur_contenant_deux_points() -> None:
    raw = (
        "D accord.\n###\nTYPE: legitime\nOBJET: rendez-vous a 14:30\nACTION: continuer"
    )
    parsed = parse_llm_response(raw)
    assert parsed.objet == "rendez-vous a 14:30"


def test_insensible_a_la_casse_des_cles() -> None:
    raw = "Salut.\n###\ntype: legitime\ninterlocuteur: Marie\naction: CONTINUER"
    parsed = parse_llm_response(raw)
    assert parsed.type == "legitime"
    assert parsed.interlocuteur == "Marie"
    assert parsed.action == "continuer"


def test_lignes_vides_et_parasites_ignorees() -> None:
    raw = "Bonjour.\n###\n\nTYPE: inconnu\n\n   \nOBJET: indetermine\n"
    parsed = parse_llm_response(raw)
    assert parsed.type == "inconnu"
    assert parsed.objet == "indetermine"
