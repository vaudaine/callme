"""Tests des préfixes ARCEP réservés au démarchage (module pur)."""

from __future__ import annotations

from callme.rag.arcep import is_arcep_demarchage_prefix


def test_prefixe_npv_national() -> None:
    assert is_arcep_demarchage_prefix("01 62 34 56 78") is True


def test_prefixe_npv_e164() -> None:
    assert is_arcep_demarchage_prefix("+33424123456") is True


def test_tous_les_prefixes_metropole() -> None:
    for p in (
        "0162",
        "0163",
        "0270",
        "0271",
        "0377",
        "0378",
        "0424",
        "0425",
        "0568",
        "0569",
        "0948",
        "0949",
    ):
        assert is_arcep_demarchage_prefix(p + "345678") is True, f"{p} devrait matcher"


def test_prefixe_npv_outremer() -> None:
    assert is_arcep_demarchage_prefix("0947512345") is True


def test_mobile_ordinaire_ne_matche_pas() -> None:
    assert is_arcep_demarchage_prefix("06 12 34 56 78") is False


def test_fixe_ordinaire_ne_matche_pas() -> None:
    assert is_arcep_demarchage_prefix("01 42 34 56 78") is False


def test_none_et_invalide() -> None:
    assert is_arcep_demarchage_prefix(None) is False
    assert is_arcep_demarchage_prefix("pas un numero") is False
