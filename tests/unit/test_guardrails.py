"""Tests des garde-fous (nettoyage et validation des sorties)."""

from __future__ import annotations

from callme.guardrails import (
    enforce_max_sentences,
    is_degenerate,
    mask_phone,
    strip_metadata,
)


def test_strip_metadata_sans_delimiteur() -> None:
    txt = "TYPE: legitime\nACTION: raccrocher"
    assert strip_metadata(txt).strip() == ""


def test_strip_metadata_phrase_puis_meta() -> None:
    txt = "Bonjour Paul, je transmets. ### TYPE: legitime"
    assert strip_metadata(txt).strip() == "Bonjour Paul, je transmets."


def test_strip_metadata_parole_normale_intacte() -> None:
    txt = "Quel type de message voulez-vous laisser ?"
    assert strip_metadata(txt) == txt


def test_is_degenerate() -> None:
    assert is_degenerate("TYPE: legitime") is True
    assert is_degenerate("   ") is True
    assert is_degenerate("Bonjour Paul.") is False


def test_enforce_max_sentences() -> None:
    txt = "Une. Deux. Trois. Quatre."
    assert enforce_max_sentences(txt, 2) == "Une. Deux."


def test_mask_phone() -> None:
    assert mask_phone("tel:+33612345678") == "tel:+33•••••••78"
    assert mask_phone("name:paul") == "name:paul"


def test_strip_metadata_coupe_message() -> None:
    txt = "C'est noté.\nMESSAGE: rappeler demain"
    assert strip_metadata(txt).strip() == "C'est noté."
