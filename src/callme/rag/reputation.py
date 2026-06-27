"""Réputation des numéros appelants : compteurs de classification par numéro.

Donnée **globale et partagée** (pas privée à un destinataire) : si un numéro
arnaque quelqu'un, tout le monde a intérêt à le savoir. La clé est donc le seul
numéro normalisé — pas d'owner_id ici (contrairement aux souvenirs/profils).

On distingue les classements **automatiques** (par l'IA) et **manuels** (par
l'humain via l'app), car un classement humain fait autorité et sera pondéré
différemment dans l'app.

Ce module est pur (calculs sur des dicts) et testable sans base ; la persistance
SQL est dans :class:`PhoneReputationStore`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

CLASSES = ("frauduleux", "demarchage", "legitime", "inconnu")


def _empty_counts() -> dict[str, int]:
    return dict.fromkeys(CLASSES, 0)


@dataclass
class Reputation:
    """Réputation d'un numéro : compteurs IA et humain par classe."""

    phone: str
    auto: dict[str, int] = field(default_factory=_empty_counts)
    manual: dict[str, int] = field(default_factory=_empty_counts)

    def bump(self, call_type: str, manual: bool = False) -> None:
        """Incrémente le compteur de la classe (auto par défaut, ou manuel)."""
        if call_type not in CLASSES:
            call_type = "inconnu"
        target = self.manual if manual else self.auto
        target[call_type] += 1

    def total_auto(self) -> int:
        return sum(self.auto.values())

    def total_manual(self) -> int:
        return sum(self.manual.values())

    def percentages(self, *, prefer_manual: bool = True) -> dict[str, float]:
        """Pourcentage par classe pour l'affichage (pop-up de l'app).

        Si ``prefer_manual`` et qu'il existe au moins un classement humain, on se
        base sur les compteurs manuels (l'humain fait autorité) ; sinon sur l'IA.
        Renvoie un dict vide si aucune donnée.
        """
        use_manual = prefer_manual and self.total_manual() > 0
        counts = self.manual if use_manual else self.auto
        total = sum(counts.values())
        if total == 0:
            return {}
        return {cls: 100.0 * counts[cls] / total for cls in CLASSES}

    def dominant(self, *, prefer_manual: bool = True) -> str | None:
        """Classe majoritaire (pour un verdict rapide), ou None si aucune donnée."""
        pct = self.percentages(prefer_manual=prefer_manual)
        if not pct:
            return None
        return max(pct, key=pct.get)
