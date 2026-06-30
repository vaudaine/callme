"""Tests du modèle de réglages utilisateur (pur)."""

from __future__ import annotations

from callme.rag.settings_model import DEFAULT_OWNER, UserSettings


def test_defauts() -> None:
    s = UserSettings()
    assert s.owner_id == DEFAULT_OWNER
    assert s.auto_filter is False


def test_owner_explicite() -> None:
    s = UserSettings(owner_id="alice", auto_filter=True)
    assert s.owner_id == "alice"
    assert s.auto_filter is True
