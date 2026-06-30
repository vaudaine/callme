"""Tests des endpoints API (repli gracieux quand les stores sont absents)."""

from __future__ import annotations

import asyncio

from callme.voip import server


def test_get_settings_sans_store() -> None:
    # Au repos (pas de lifespan), settings est None -> valeurs par défaut.
    res = asyncio.run(server.get_settings())
    assert res["auto_filter"] is False
    assert res["persisted"] is False


def test_get_reputation_sans_store() -> None:
    res = asyncio.run(server.get_reputation("+33612345678"))
    assert "error" in res


def test_post_settings_sans_store() -> None:
    res = asyncio.run(server.update_settings({"auto_filter": True}))
    assert "error" in res


def test_post_reputation_sans_store() -> None:
    res = asyncio.run(
        server.classify_reputation("+33612345678", {"classe": "frauduleux"})
    )
    assert "error" in res
