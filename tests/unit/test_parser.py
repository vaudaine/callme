"""Tests du parsing de la réponse LLM (partie parlée + classification)."""

from __future__ import annotations

from callme.classification import Action, CallType, parse_llm_response


def test_demarchage_complet() -> None:
    raw = (
        "Merci, mais nous ne sommes pas intéressés. Bonne journée.\n"
        "###\n"
        "TYPE: demarchage\n"
        "INTERLOCUTEUR: vendeur de fenêtres\n"
        "OBJET: démarchage rénovation\n"
        "ACTION: raccrocher\n"
    )
    r = parse_llm_response(raw)
    assert r.spoken == "Merci, mais nous ne sommes pas intéressés. Bonne journée."
    assert r.call_type is CallType.DEMARCHAGE
    assert r.interlocuteur == "vendeur de fenêtres"
    assert r.objet == "démarchage rénovation"
    assert r.action is Action.RACCROCHER
    assert r.should_hangup is True


def test_fraude_sans_parole() -> None:
    raw = "\n###\nTYPE: frauduleux\nACTION: raccrocher\n"
    r = parse_llm_response(raw)
    assert r.spoken == ""
    assert r.call_type is CallType.FRAUDULEUX
    assert r.should_hangup is True


def test_legitime_continue() -> None:
    raw = (
        "Bonjour Paul, je transmets votre message.\n###\n"
        "TYPE: legitime\nINTERLOCUTEUR: Paul\nOBJET: parler à Marie\nACTION: continuer"
    )
    r = parse_llm_response(raw)
    assert r.call_type is CallType.LEGITIME
    assert r.interlocuteur == "Paul"
    assert r.action is Action.CONTINUER
    assert r.should_hangup is False


def test_sans_delimiteur_tout_parle() -> None:
    raw = "Bonjour, qui êtes-vous ?"
    r = parse_llm_response(raw)
    assert r.spoken == "Bonjour, qui êtes-vous ?"
    assert r.call_type is CallType.INCONNU
    assert r.action is Action.CONTINUER


def test_type_inconnu_est_coerce() -> None:
    raw = "Heu.\n###\nTYPE: bizarre\nACTION: nawak\n"
    r = parse_llm_response(raw)
    assert r.call_type is CallType.INCONNU
    assert r.action is Action.CONTINUER


def test_casse_et_espaces_ignores() -> None:
    raw = "Ok.\n###\n  type :  LEGITIME  \n  action : RACCROCHER \n"
    r = parse_llm_response(raw)
    assert r.call_type is CallType.LEGITIME
    assert r.action is Action.RACCROCHER


def test_lignes_meta_malformees_ignorees() -> None:
    raw = "Ok.\n###\nune ligne sans deux-points\nTYPE: legitime\n\n"
    r = parse_llm_response(raw)
    assert r.call_type is CallType.LEGITIME


def test_champs_absents_valent_inconnu() -> None:
    raw = "Ok.\n###\nTYPE: legitime\n"
    r = parse_llm_response(raw)
    assert r.interlocuteur == "inconnu"
    assert r.objet == "inconnu"


def test_raccrocher_mal_orthographie() -> None:
    raw = "Au revoir.\n###\nTYPE: legitime\nACTION: transmis et raccroché"
    r = parse_llm_response(raw)
    assert r.action is Action.RACCROCHER
    assert r.should_hangup is True


def test_metadonnees_sans_delimiteur() -> None:
    # Le modèle oublie le '###' et ne produit QUE les métadonnées
    raw = "TYPE: legitime\nINTERLOCUTEUR: Philippe\nOBJET: dîner\nACTION: raccrocher"
    r = parse_llm_response(raw)
    assert r.spoken == ""  # rien à prononcer
    assert r.interlocuteur == "Philippe"
    assert r.action is Action.RACCROCHER


def test_parole_puis_metadonnees_sans_delimiteur() -> None:
    raw = "Bonjour Paul, je transmets.\nTYPE: legitime\nACTION: continuer"
    r = parse_llm_response(raw)
    assert r.spoken == "Bonjour Paul, je transmets."
    assert r.call_type is CallType.LEGITIME


def test_message_extrait() -> None:
    raw = (
        "C'est noté, je transmettrai.\n###\n"
        "TYPE: legitime\nINTERLOCUTEUR: Paul\nACTION: continuer\n"
        "MESSAGE: Le rendez-vous de mardi est décalé à 16 heures."
    )
    r = parse_llm_response(raw)
    assert r.message == "Le rendez-vous de mardi est décalé à 16 heures."
    assert r.spoken == "C'est noté, je transmettrai."


def test_message_absent_vaut_none() -> None:
    raw = "Bonjour.\n###\nTYPE: legitime\nACTION: continuer"
    r = parse_llm_response(raw)
    assert r.message is None


def test_rendezvous_extrait() -> None:
    raw = (
        "C'est noté, je transmets votre demande de rendez-vous.\n###\n"
        "TYPE: legitime\nINTERLOCUTEUR: patient\nACTION: continuer\n"
        "RENDEZVOUS: mardi prochain 14h, consultation"
    )
    r = parse_llm_response(raw)
    assert r.rendezvous == "mardi prochain 14h, consultation"
    assert r.message is None


def test_rendezvous_absent_vaut_none() -> None:
    raw = "Bonjour.\n###\nTYPE: legitime\nACTION: continuer"
    r = parse_llm_response(raw)
    assert r.rendezvous is None
