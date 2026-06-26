"""Tests de l'identification de l'appelant (numéro prioritaire, nom en secours)."""

from __future__ import annotations

from callme.rag.identity import caller_id, normalize_name, normalize_phone


def test_normalize_phone_national() -> None:
    assert normalize_phone("06 12 34 56 78") == "+33612345678"


def test_normalize_phone_separateurs() -> None:
    assert normalize_phone("09.87.65.43.21") == "+33987654321"


def test_normalize_phone_international_0033() -> None:
    assert normalize_phone("0033612345678") == "+33612345678"


def test_normalize_phone_deja_plus33() -> None:
    assert normalize_phone("+33612345678") == "+33612345678"


def test_normalize_phone_invalide() -> None:
    assert normalize_phone("") is None
    assert normalize_phone(None) is None
    assert normalize_phone("1234") is None


def test_normalize_name_accents_et_casse() -> None:
    assert normalize_name("  Aurélie  DUPONT ") == "aurelie dupont"


def test_normalize_name_inconnu_est_none() -> None:
    assert normalize_name("inconnu") is None
    assert normalize_name("") is None
    assert normalize_name(None) is None


def test_caller_id_priorite_au_numero() -> None:
    # Numéro ET nom présents -> on prend le numéro
    assert caller_id("06 12 34 56 78", "Paul") == "tel:+33612345678"


def test_caller_id_secours_sur_nom() -> None:
    # Pas de numéro exploitable -> on se rabat sur le nom
    assert caller_id(None, "Marie Curie") == "name:marie curie"


def test_caller_id_non_identifiable() -> None:
    assert caller_id(None, "inconnu") is None
    assert caller_id("", None) is None
