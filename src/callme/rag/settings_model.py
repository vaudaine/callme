"""Réglages par utilisateur (préférences de l'application).

Pour l'instant : le filtrage automatique des numéros indésirables. Stocké côté
serveur (source de vérité unique et persistante) et non sur le téléphone, qui
n'est qu'une télécommande qui lit/écrit ces réglages.

Structuré multi-tenant dès maintenant via ``owner_id`` (valeur ``"default"`` tant
qu'il n'y a qu'un utilisateur) : le jour où l'authentification arrive, on remplit
la vraie valeur sans refaire la table.

Ce module est pur (un dataclass) ; la persistance SQL est dans
:class:`UserSettingsStore`.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_OWNER = "default"


@dataclass
class UserSettings:
    """Préférences d'un utilisateur."""

    owner_id: str = DEFAULT_OWNER
    # Filtrage automatique : raccrocher d'emblée les numéros à mauvaise réputation.
    auto_filter: bool = False
