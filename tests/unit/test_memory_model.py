"""Tests du découpage de conversation en souvenirs."""

from __future__ import annotations

from callme.rag.memory_model import MemoryRecord, chunk_conversation


def test_un_echange_simple() -> None:
    convo = [
        {"speaker": "caller", "text": "Bonjour, je suis Paul."},
        {"speaker": "assistant", "text": "Bonjour Paul, que puis-je pour vous ?"},
    ]
    records = chunk_conversation(convo, caller_id="tel:+33612345678")
    assert len(records) == 1
    assert "Paul" in records[0].text
    assert "Assistant" in records[0].text
    assert records[0].caller_id == "tel:+33612345678"


def test_deux_echanges_donnent_deux_souvenirs() -> None:
    convo = [
        {"speaker": "caller", "text": "Bonjour."},
        {"speaker": "assistant", "text": "Bonjour, qui êtes-vous ?"},
        {"speaker": "caller", "text": "Paul, pour le repas de dimanche."},
        {"speaker": "assistant", "text": "Très bien, je transmets."},
    ]
    records = chunk_conversation(convo, caller_id="name:paul")
    assert len(records) == 2


def test_tours_vides_ignores() -> None:
    convo = [
        {"speaker": "caller", "text": "   "},
        {"speaker": "assistant", "text": "Allô ?"},
    ]
    records = chunk_conversation(convo, caller_id="x")
    assert len(records) == 1
    assert "Appelant" not in records[0].text


def test_appelant_sans_reponse_est_garde() -> None:
    convo = [{"speaker": "caller", "text": "Vous m'entendez ?"}]
    records = chunk_conversation(convo, caller_id="x")
    assert len(records) == 1
    assert "Vous m'entendez" in records[0].text


def test_metadata_complete() -> None:
    rec = MemoryRecord(
        caller_id="tel:+33612345678",
        text="...",
        call_type="legitime",
        interlocuteur="Paul",
        objet="repas de dimanche",
    )
    meta = rec.metadata()
    assert meta["caller_id"] == "tel:+33612345678"
    assert meta["call_type"] == "legitime"
    assert meta["interlocuteur"] == "Paul"
    assert meta["objet"] == "repas de dimanche"
    assert "timestamp" in meta
